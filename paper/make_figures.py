"""Recreate the paper figures from the recorded midterm outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

repo = Path(__file__).resolve().parents[1]
results = repo / "results"
out = repo / "paper/figures"
out.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#727983", "axes.labelcolor": "#202938",
                     "axes.titleweight": "bold", "axes.titlesize": 8.5, "pdf.fonttype": 42,
                     "xtick.major.size": 2, "ytick.major.size": 2})
blue, teal = "#315799", "#00776B"
names = ["Naive", "Sinusoidal", "Learned", "RoPE", "WavePrune"]
colors = ["#9D5080", "#AE5A13", "#535B68", blue, teal]
styles = [":", "--", "-.", "-", "-"]
markers = ["v", "s", "^", "o", "D"]


def export(fig, name):
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


metrics = json.loads((results / "figures/metrics.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(6.18, 2.0), sharey=True)
for ax, field, title in zip(axes, ["train_loss", "val_loss"],
                            ["Training intervals", "Checkpoint selection"]):
    for i, row in enumerate(metrics):
        log = read_csv(results / "logs" / (row["model"] + ".csv"))
        ax.plot([int(r["step"]) for r in log], [float(r[field]) for r in log],
                color=colors[i], marker=markers[i], markersize=3, linestyle=styles[i],
                label=names[i], lw=1.35)
    ax.set_xticks([200, 600, 1000, 1400, 1600])
    ax.set_xlabel("Optimizer step")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color="#E4E9ED")
    ax.set_axisbelow(True)
axes[0].set_ylabel("Loss (nats)")
fig.subplots_adjust(wspace=.12, left=.08, right=.985, bottom=.22, top=.86)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, -.035),
           ncol=5, frameon=False, handlelength=2.2, columnspacing=1.3)
export(fig, "learning")

suffix = read_csv(results / "figures/matched_suffix.csv")
fig, ax = plt.subplots(figsize=(3.02, 1.87))
for i in [3, 4]:
    row = metrics[i]
    values = [float(r["ppl"]) for r in suffix if r["model"] == row["model"] and r["source"] == "all"]
    ax.plot(range(3), values, lw=1.6, marker=markers[i], ms=4, color=colors[i], label=names[i])
    for j, value in enumerate(values):
        ax.annotate(f"{value:.2f}", (j, value), xytext=(0, 5 if i == 3 else -11),
                    color=colors[i], ha="center", textcoords="offset points", fontsize=7.5)
ax.set_xticks(range(3), ["128", "256", "512"])
ax.set_xlim(-.24, 2.24)
ax.set_ylim(116, 144)
ax.set_yticks([120, 130, 140])
ax.set_xlabel("Input length (tokens)")
ax.set_ylabel("Perplexity")
ax.grid(axis="y", color="#E4E9ED")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", fontsize=7.5, handlelength=1.4, borderpad=.1)
export(fig, "suffix")

stats = json.loads((results / "eda/eda_summary.json").read_text())
labels = ["AO-CHILDES", "Spoken BNC", "Book Test", "Children's stories", "Gutenberg",
          "OpenSubtitles", "QED", "Simple Wikipedia", "Switchboard", "Wikipedia"]
pairs = sorted((100 * v["words"]/stats["words"], name) for name, v in zip(labels, stats["per_source"].values()))
fig, ax = plt.subplots(figsize=(3.05, 2.08))
vals, keys = zip(*pairs)
bars = ax.barh(keys, vals, height=.65, color=teal)
ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=7)
ax.set_xlim(0, 14)
ax.set_xticks([0, 5, 10])
ax.tick_params(axis="y", labelsize=7.5, length=0)
ax.set_xlabel("Share of whitespace-delimited words (%)")
ax.spines["left"].set_visible(False)
export(fig, "sources")
