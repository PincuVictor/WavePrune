import math

import torch
from torch import nn

MODES = ("naive", "sinusoidal", "learned", "rope", "waveprune")


class Positions(nn.Module):
    def __init__(self, mode, d_model, heads, length, periods):
        super().__init__()
        if mode not in MODES or d_model % (2 * heads) or periods <= 0:
            raise ValueError("Check mode, even head width and positive period count")
        self.mode = mode
        self.length = length
        width = d_model // heads
        pos = torch.arange(4 * length)
        delta = pos[:, None] - pos
        self.register_buffer("future", delta < 0, persistent=False)
        self.groups = []
        if mode == "learned":
            self.table = nn.Embedding(length, d_model)
            nn.init.normal_(self.table.weight, std=0.02)
        elif mode == "naive":
            # Use one channel since pre-LayerNorm would erase a uniform shift.
            table = torch.zeros(len(pos), d_model)
            table[:, 0] = (pos + 1) / length
            self.register_buffer("table", table)
        else:
            dim = d_model if mode == "sinusoidal" else width
            freq = 10000 ** (-torch.arange(0, dim, 2).float() / dim)
            phase = pos[:, None] * freq
            if mode == "sinusoidal":
                self.register_buffer("table", torch.stack(
                    (phase.sin(), phase.cos()), -1).flatten(1))
            else:
                self.register_buffer("sin", phase.sin())
                self.register_buffer("cos", phase.cos())
            if mode == "waveprune":
                # Du et al. section 3.1. Equal integer windows share a matmul.
                start = 0
                for f in freq.tolist():
                    end = start + 2
                    window = min(len(pos), math.floor(periods * math.tau / f))
                    if self.groups and window == self.groups[-1][2]:
                        self.groups[-1] = (self.groups[-1][0], end, window)
                    else:
                        self.groups.append((start, end, window))
                    start = end
                for _, _, w in self.groups:
                    self.register_buffer(f"mask_{w}", delta > w, persistent=False)

    def forward(self, x):
        n = x.size(1)
        if self.mode == "learned":
            return x + self.table.weight[:n]
        if self.mode in ("naive", "sinusoidal"):
            return x + self.table[:n]
        return x

    def rotate(self, x):
        a, b = x[..., ::2], x[..., 1::2]
        s, c = self.sin[:x.size(-2)], self.cos[:x.size(-2)]
        return torch.stack((a*c - b*s, a*s + b*c), -1).flatten(-2)

    def scores(self, q, k):
        n, width = q.shape[-2:]
        if self.mode in ("rope", "waveprune"):
            q, k = self.rotate(q), self.rotate(k)
        if self.mode == "waveprune":
            logits = 0
            for lo, hi, w in self.groups:
                if w >= n - 1:
                    logits = logits + q[..., lo:] @ k[..., lo:].transpose(-2, -1)
                    break
                part = q[..., lo:hi] @ k[..., lo:hi].transpose(-2, -1)
                logits = logits + part.masked_fill(getattr(self, f"mask_{w}")[:n, :n], 0)
        else:
            logits = q @ k.transpose(-2, -1)
        return (logits / math.sqrt(width)).masked_fill(self.future[:n, :n], -torch.inf)
