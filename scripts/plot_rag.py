from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/rag_results.json", type=Path)
    parser.add_argument("--out", default="results/rag_recall.svg", type=Path)
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    names = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    labels = ["BM25", "Dense (BGE)", "Hybrid (RRF)", "Hybrid + Rerank"]
    metrics = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"]
    metric_labels = ["Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5"]
    colors = ["#94a3b8", "#60a5fa", "#34d399", "#f59e0b"]

    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    for i, (name, label, color) in enumerate(zip(names, labels, colors)):
        values = [results["configs"][name]["metrics"][m] for m in metrics]
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score")
    ax.set_title("Synthetic Chinese RAG retrieval benchmark (200 queries, 400 chunks)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight")


if __name__ == "__main__":
    main()
