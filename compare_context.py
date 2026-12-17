"""Compare the same final targets with progressively more preceding context."""
import argparse
import csv
import json
import math
from pathlib import Path

from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from src.download_data import SOURCES
from src.model import Decoder
from src.tokenizer import dev_splits


@torch.inference_mode()
def compare(root):
    cfg = json.loads((root / "run.json").read_text())["config"]
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    _, held = dev_splits(tok, cfg)
    n = cfg["train_seq_len"]
    inputs = held[:, :-1].reshape(len(SOURCES), -1, 4*n)
    labels = held[:, 1:].reshape_as(inputs)[:, :, -n:]
    rows = []
    for mode in ("rope", "waveprune"):
        ckpt = torch.load(root / "checkpoints" / f"{mode}.pt", map_location="cpu", weights_only=True)
        model = Decoder(cfg, mode).eval()
        model.load_state_dict(ckpt["model"])
        for length in (n, 2*n, 4*n):
            losses = []
            for source, x, y in zip(SOURCES, inputs, labels):
                logits = model(x[:, -length:])[:, -n:]
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
                losses.append(loss)
                rows.append((mode, length, source, y.numel(), loss, math.exp(loss)))
            avg = sum(losses) / len(losses)
            rows.append((mode, length, "all", labels.numel(), avg, math.exp(avg)))
            print(mode, length, "matched suffix PPL", round(math.exp(avg), 3))
    with (root / "figures/matched_suffix.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "context", "source", "targets", "loss", "ppl"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.output)
