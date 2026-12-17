import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from src.download_data import SOURCES, prepare, REVISION
from src.eda import analyze, plt, save
from src.evaluate import unigram
from src.pos_embeddings import MODES
from src.tokenizer import prepare_tokens
from src.train import train


def report(rows, cfg, root):
    out = root / "figures"
    length = cfg["train_seq_len"]
    table = [f"| Model | Step | Params | Loss | PPL {length} | PPL {2*length} | PPL {4*length} | Top-1 | Distinct | Tokens/s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    colors = ["#375e98", "#da812d", "#217974", "#835398", "#bb4047"]
    for row in rows:
        extra = ["N/A" if row[k] is None else f"{row[k]:.2f}" for k in ("ppl_2x", "ppl_4x")]
        table.append(f"| {row['model']} | {row['step']} | {row['params']:,} | {row['val_loss']:.4f} | "
                     f"{row['val_ppl']:.2f} | {extra[0]} | {extra[1]} | {row['accuracy']:.2%} | "
                     f"{row['distinct_predictions']} | {row['tokens_per_sec']:,} |")
    (out / "summary_table.md").write_text("\n".join(table) + "\n", encoding="utf8")
    for field, title in [("train_loss", "Training loss by interval"),
                         ("val_loss", "Validation loss for checkpoint selection")]:
        plt.figure(figsize=(8, 4.5))
        for row, color in zip(rows, colors):
            name = row["model"]
            with (root / "logs" / f"{name}.csv").open() as file:
                log = list(csv.DictReader(file))
            plt.plot([int(r["step"]) for r in log], [float(r[field]) for r in log],
                     label=name, color=color, marker="o", markersize=4)
        plt.legend()
        plt.xlabel("Optimizer step")
        plt.ylabel("Cross-entropy (nats)")
        plt.title(title)
        save(out / f"{field}_curves.png")
    plt.figure(figsize=(8, 4.5))
    for i, key in enumerate(("val_ppl", "ppl_2x", "ppl_4x")):
        plt.bar(np.arange(len(rows)) + (i-1)*0.25, [r[key] or np.nan for r in rows],
                0.24, label=f"{length * 2**i} tokens", color=colors[i])
    plt.xticks(range(len(rows)), MODES)
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.ylabel("Perplexity")
    plt.title("Held-out development perplexity by context length")
    save(out / "ppl_comparison.png")


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fast", "midterm", "full"], default="fast")
    parser.add_argument("--max_tokens", type=int, help="Training BPE cap, 0 for all")
    parser.add_argument("--output", type=Path, help="Override results directory")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    presets = {key: cfg.pop(key) for key in ("fast", "midterm")}
    cfg.update(presets.get(args.mode, {}))
    if args.max_tokens is not None:
        cfg["max_tokens"] = args.max_tokens
    if cfg["max_tokens"] < 0 or cfg["eval_tokens"] <= 0 or cfg["eval_tokens"] % (
            len(SOURCES) * 4 * cfg["train_seq_len"]):
        parser.error("Use a nonnegative cap and a multiple of 4 contexts per source")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1 if args.mode == "fast" else min(6, torch.get_num_threads()))
    root = args.output or (Path("results") if args.mode == "midterm" else Path("results", args.mode))
    for folder in ("eda", "logs", "checkpoints", "figures"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    prepare()
    data, starts, dev, held, records, tokenizer = prepare_tokens(cfg, root)
    stats = analyze(records, data, tokenizer, root / "eda")
    baseline = unigram(data, held, cfg["vocab_size"])
    print(device, stats["tokens"], "training tokens, unigram PPL", baseline["ppl"], flush=True)
    data, dev, held = data.to(device), dev.to(device), held.to(device)
    rows = []
    for name in MODES:
        rows.append(train(name, cfg, data, starts, dev, held, root))
        (root / "figures/metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    report(rows, cfg, root)
    seconds = time.perf_counter() - start
    hashes = {str(path.as_posix()): hashlib.sha256(path.read_bytes()).hexdigest()
              for split in ("10M", "dev") for source in SOURCES
              for path in [Path("data", split, source + ".txt")]}
    (root / "run.json").write_text(json.dumps(dict(mode=args.mode, config=cfg, unigram=baseline,
        device=device, threads=torch.get_num_threads(), revision=REVISION, seconds=seconds,
        torch=torch.__version__, sources_sha256=hashes), indent=2))
    print(f"Finished on {device} in {seconds:.1f}s")


if __name__ == "__main__":
    main()
