import math
from statistics import median
import time

import torch
from torch.nn import functional as F


def loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


@torch.inference_mode()
def validate(model, streams, length, batch, predictions=False):
    """Reshape each source independently. All lengths score the same targets."""
    model.eval()
    if (streams.size(1) - 1) % length:
        raise ValueError("Each source must contain a whole number of evaluation blocks")
    x = streams[:, :-1].reshape(-1, length)
    y = streams[:, 1:].reshape_as(x)
    total = 0.0
    guesses = []
    start = time.perf_counter()
    for i in range(0, len(x), batch):
        logits = model(x[i:i+batch])
        targets = y[i:i+batch]
        total += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item()
        if predictions:
            guesses.append(logits.argmax(dim=-1))
    result = dict(loss=total / x.numel(), rate=x.numel() / (time.perf_counter() - start))
    if predictions:
        pred = torch.cat(guesses)
        result.update(accuracy=(pred == y).sum().item() / y.numel(),
                      distinct_predictions=pred.unique().numel())
    return result


def unigram(data, held, vocab_size):
    counts = data.bincount(minlength=vocab_size).double() + 1
    targets = held[:, 1:]
    mean_loss = -(counts / counts.sum()).log()[targets].mean().item()
    return dict(ppl=math.exp(mean_loss), accuracy=(targets == counts.argmax()).sum().item()
                / targets.numel())


def evaluate(model, mode, held, cfg):
    length, batch = cfg["train_seq_len"], cfg["batch_size"]
    val = validate(model, held, length, batch, predictions=True)
    # One untimed warm-up, then five full forward + loss passes without argmax.
    validate(model, held, length, batch)
    rates = [round(validate(model, held, length, batch)["rate"]) for _ in range(5)]
    row = dict(model=mode, params=sum(p.numel() for p in model.parameters()),
               val_loss=val["loss"], val_ppl=math.exp(val["loss"]),
               accuracy=val["accuracy"], distinct_predictions=val["distinct_predictions"],
               tokens_per_sec=median(rates), throughput_samples=rates)
    for scale in (2, 4):
        row[f"ppl_{scale}x"] = None if mode == "learned" else math.exp(
            validate(model, held, length*scale, max(1, batch//scale))["loss"])
    return row
