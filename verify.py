"""Check the attention rule and artifacts from the most recent run."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from PIL import Image
from tokenizers import Tokenizer
import torch

from src.download_data import SOURCES
from src.evaluate import validate
from src.model import Decoder
from src.tokenizer import dev_splits
from src.pos_embeddings import MODES, Positions


def check_scores():
    torch.manual_seed(42)
    n = 64
    q, k = torch.randn(2, 1, 2, n, 16)
    wave = Positions("waveprune", 32, 2, n, 1)
    actual = wave.scores(q, k)
    delta = torch.arange(n)[:, None] - torch.arange(n)
    expected = torch.zeros_like(actual)
    for i in range(8):
        angle = delta * (10000 ** (-i/8))
        a, b = q[..., 2*i, None], q[..., 2*i+1, None]
        c, d = k[..., None, :, 2*i], k[..., None, :, 2*i+1]
        term = (a*c + b*d)*angle.cos() + (a*d - b*c)*angle.sin()
        expected += term * (angle <= math.tau)
    torch.testing.assert_close(actual, (expected/4).masked_fill(delta < 0, -torch.inf),
                               atol=1e-5, rtol=1e-5)
    rope = Positions("rope", 32, 2, n, 1).scores(q, k)
    torch.testing.assert_close(actual[..., :7, :7], rope[..., :7, :7])
    assert not torch.allclose(actual[..., 7, 0], rope[..., 7, 0])


def check_results(root, artifacts_only):
    run = json.loads((root / "run.json").read_text())
    cfg = run["config"]
    table = (root / "figures/summary_table.md").read_text()
    stats = json.loads((root / "eda/eda_summary.json").read_text())
    assert set(stats["per_source"]) == set(SOURCES)
    for key in ("tokens", "words", "lines", "characters"):
        assert sum(s[key] for s in stats["per_source"].values()) == stats[key]
    assert not cfg["max_tokens"] or stats["tokens"] <= cfg["max_tokens"]
    for path in ["eda/source_distribution", "eda/length_distribution", "eda/zipf_curve",
                 "figures/val_loss_curves", "figures/train_loss_curves", "figures/ppl_comparison"]:
        with Image.open(root / f"{path}.png") as plot:
            plot.verify()
    metrics = json.loads((root / "figures/metrics.json").read_text())
    assert tuple(row["model"] for row in metrics) == MODES
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    assert tok.get_vocab_size() == cfg["vocab_size"] == stats["vocabulary_size"]
    length, batch = cfg["train_seq_len"], cfg["batch_size"]
    if not artifacts_only:
        for path, digest in run["sources_sha256"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
        dev, held = dev_splits(tok, cfg)
        assert dev.shape == held.shape == (len(SOURCES), cfg["eval_tokens"] // len(SOURCES) + 1)
    for row in metrics:
        mode = row["model"]
        assert f"| {mode} |" in table and f"{row['val_ppl']:.2f}" in table
        assert math.isclose(math.exp(row["val_loss"]), row["val_ppl"])
        assert len(row["throughput_samples"]) == 5
        assert median(row["throughput_samples"]) == row["tokens_per_sec"] > 0
        assert 0 <= row["accuracy"] <= 1
        assert 1 <= row["distinct_predictions"] <= cfg["vocab_size"]
        for key in ("ppl_2x", "ppl_4x"):
            assert (row[key] is None) == (mode == "learned")
        with (root / f"logs/{mode}.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert int(rows[-1]["step"]) == cfg["max_steps"]
        assert all(math.isfinite(float(v)) for entry in rows for v in entry.values())
        best = min(rows, key=lambda r: float(r["val_loss"]))
        assert row["step"] == int(best["step"])
        assert row["selection_loss"] == float(best["val_loss"])
        if artifacts_only:
            continue
        checkpoint = torch.load(root / f"checkpoints/{mode}.pt", map_location="cpu", weights_only=True)
        assert checkpoint["step"] == row["step"] and checkpoint["config"] == cfg
        assert checkpoint["mode"] == mode
        model = Decoder(cfg, mode).eval()
        model.load_state_dict(checkpoint["model"])
        assert row["params"] == sum(p.numel() for p in model.parameters())
        ids = torch.randint(cfg["vocab_size"], (1, length))
        with torch.no_grad():
            torch.testing.assert_close(model(ids)[:, :8], model(ids[:, :8]), atol=1e-5, rtol=1e-5)
        selection = validate(model, dev, length, batch)
        assert math.isclose(selection["loss"], row["selection_loss"], rel_tol=1e-5)
        result = validate(model, held, length, batch, predictions=True)
        assert math.isclose(result["loss"], row["val_loss"], rel_tol=1e-5)
        assert abs(result["accuracy"] - row["accuracy"]) <= 1 / cfg["eval_tokens"]
        if run["device"] == "cpu":
            assert result["distinct_predictions"] == row["distinct_predictions"]
        if mode != "learned":
            for scale in (2, 4):
                result = validate(model, held, scale * length, max(1, batch // scale))
                assert math.isclose(math.exp(result["loss"]), row[f"ppl_{scale}x"], rel_tol=1e-5)
        print(mode, "checkpoint and held-out scores verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--artifacts-only", action="store_true", help="Skip data and weight checks")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_scores()
    check_results(args.output, args.artifacts_only)
    print("WavePrune reference and artifact checks passed.")
