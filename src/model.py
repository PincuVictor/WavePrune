from torch import nn
from .pos_embeddings import Positions


class Block(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.GELU(),
                                nn.Linear(ff, d), nn.Dropout(dropout))

    def forward(self, x, positions):
        b, t, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        mix = positions.scores(q, k).softmax(-1) @ v
        x = x + self.out(mix.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self, cfg, pos_emb_type):
        super().__init__()
        d, h = cfg["d_model"], cfg["n_heads"]
        self.embed = nn.Embedding(cfg["vocab_size"], d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, h, cfg["d_ff"], cfg["dropout"])
                                    for _ in range(cfg["n_layers"]))
        self.norm = nn.LayerNorm(d)
        self.positions = Positions(pos_emb_type, d, h, cfg["train_seq_len"],
                                   cfg["waveprune_periods"])

    def forward(self, ids):
        x = self.positions(self.embed(ids))
        for block in self.blocks:
            x = block(x, self.positions)
        return self.norm(x) @ self.embed.weight.T
