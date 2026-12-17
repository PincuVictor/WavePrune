from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def analyze(records, data, tokenizer, out):
    sources = {}
    lengths = []
    words = Counter()
    for name, line, size in records:
        counts = sources.setdefault(name, dict(words=0, lines=0, characters=0, tokens=0))
        parts = line.split()
        words.update(parts)
        lengths.append(len(parts))
        counts["lines"] += 1
        counts["words"] += len(parts)
        counts["characters"] += len(line)
        counts["tokens"] += size
    freq = Counter(data.tolist())
    stats = dict(files=len(sources), sources=len(sources), per_source=sources,
                 lines=len(records), words=sum(lengths), tokens=len(data),
                 characters=sum(s["characters"] for s in sources.values()),
                 median_words=float(np.median(lengths)), p95_words=float(np.percentile(lengths, 95)),
                 max_words=max(lengths), duplicate_lines=len(records)-len({r[1] for r in records}),
                 unique_words=len(words), unique_tokens=len(freq),
                 vocabulary_size=tokenizer.get_vocab_size(),
                 top_20_tokens=[[tokenizer.id_to_token(i), n] for i, n in freq.most_common(20)])
    (out/"eda_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    ordered = sorted(sources, key=lambda s: sources[s]["words"])
    plt.figure(figsize=(8, 4.5))
    plt.barh(ordered, [sources[s]["words"] for s in ordered], color="#217974")
    plt.xlabel("Whitespace-delimited words")
    plt.title("BabyLM training sample by source")
    save(out/"source_distribution.png")
    plt.hist(lengths, bins=np.geomspace(1, max(2, max(lengths)+1), 32), color="#365b99")
    plt.xscale("log")
    plt.xlabel("Words per line (log scale)")
    plt.ylabel("Lines")
    plt.title("Line lengths in the training sample")
    save(out/"length_distribution.png")
    plt.loglog(range(1, len(freq)+1), sorted(freq.values(), reverse=True), color="#aa4a28")
    plt.xlabel("Token rank")
    plt.ylabel("Occurrences")
    plt.title("BPE token frequencies")
    save(out/"zipf_curve.png")
    return stats
