"""Standalone report CLI for per-query RAG results.

Given a results JSON containing ``configs.<name>.per_query`` rows (as written
by ``prodbench.rag.evaluate``), recompute Recall@K / MRR / nDCG@5 and paired
statistics (paired bootstrap CI for the Recall@K delta and exact McNemar test)
without loading any model or dataset. Outputs Markdown tables and JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .evaluate import mcnemar_exact, paired_bootstrap

DEFAULT_INPUT = Path("results/rag_results.json")
DEFAULT_SEED = 20261227
DEFAULT_SAMPLES = 2000
TESTABLE_K = (1, 3, 5)
METRIC_KEYS = ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5")
ROW_KEYS = ("hit@1", "hit@3", "hit@5", "mrr", "ndcg@5")


class ReportError(ValueError):
    """Raised when the input results file cannot be turned into a report."""


def compute_metrics(per_query: list[dict[str, Any]]) -> dict[str, float]:
    """Recompute aggregate retrieval metrics from per-query hit columns."""
    if not per_query:
        raise ReportError("per_query is empty; nothing to aggregate")
    for idx, row in enumerate(per_query):
        missing = [key for key in ROW_KEYS if key not in row]
        if missing:
            raise ReportError(f"per_query[{idx}] is missing {missing}")
    return {
        "recall@1": float(np.mean([x["hit@1"] for x in per_query])),
        "recall@3": float(np.mean([x["hit@3"] for x in per_query])),
        "recall@5": float(np.mean([x["hit@5"] for x in per_query])),
        "mrr": float(np.mean([x["mrr"] for x in per_query])),
        "ndcg@5": float(np.mean([x["ndcg@5"] for x in per_query])),
    }


def _recorded_pairs(config_names: Sequence[str], stored_paired: dict[str, Any]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for key in stored_paired:
        match: tuple[str, str] | None = None
        for baseline in sorted(config_names, key=len, reverse=True):
            prefix = f"{baseline}_vs_"
            if key.startswith(prefix) and key[len(prefix):] in config_names:
                match = (baseline, key[len(prefix):])
                break
        if match is None:
            raise ReportError(
                f"cannot parse stored comparison key {key!r} into config names; "
                "pass --baseline and --candidate explicitly"
            )
        pairs.append(match)
    return pairs


def _resolve_pairs(
    config_names: Sequence[str],
    stored_paired: dict[str, Any],
    baseline: str | None,
    candidates: Sequence[str] | None,
) -> list[tuple[str, str]]:
    recorded = _recorded_pairs(config_names, stored_paired)
    if baseline is None and not candidates:
        if not recorded:
            raise ReportError(
                "input has no 'paired' comparisons recorded; pass --baseline and --candidate"
            )
        return recorded
    if baseline is None:
        baseline = "hybrid" if "hybrid" in config_names else config_names[0]
    if baseline not in config_names:
        raise ReportError(f"unknown baseline config {baseline!r}; available: {list(config_names)}")
    if candidates:
        resolved = [(baseline, candidate) for candidate in candidates]
    else:
        resolved = [(a, b) for a, b in recorded if a == baseline]
        if not resolved:
            raise ReportError(
                f"no recorded comparisons for baseline {baseline!r}; pass --candidate"
            )
    for a, b in resolved:
        if b not in config_names:
            raise ReportError(f"unknown candidate config {b!r}; available: {list(config_names)}")
        if a == b:
            raise ReportError(f"cannot compare config {a!r} with itself")
    # De-duplicate while preserving order.
    return list(dict.fromkeys(resolved))


def _hits_for_pair(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    k: int,
    baseline: str,
    candidate: str,
) -> tuple[list[int], list[int]]:
    key = f"hit@{k}"

    def index(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for idx, row in enumerate(rows):
            if "query_id" not in row:
                raise ReportError(f"config {name!r} per_query[{idx}] has no query_id")
            query_id = row["query_id"]
            if query_id in indexed:
                raise ReportError(f"config {name!r} has duplicate query_id {query_id!r}")
            if key not in row:
                raise ReportError(f"config {name!r} per_query[{idx}] is missing {key!r}")
            value = row[key]
            if value not in (0, 1):
                raise ReportError(
                    f"config {name!r} query {query_id!r} has non-binary {key}={value!r}; "
                    "McNemar's test needs 0/1 outcomes"
                )
            indexed[query_id] = row
        return indexed

    a_index = index(baseline_rows, baseline)
    b_index = index(candidate_rows, candidate)
    if len(a_index) != len(b_index):
        raise ReportError(
            f"{baseline} has {len(a_index)} queries but {candidate} has {len(b_index)}"
        )
    a_hits: list[int] = []
    b_hits: list[int] = []
    for row in baseline_rows:
        query_id = row["query_id"]
        if query_id not in b_index:
            raise ReportError(f"query_id {query_id!r} from {baseline} is missing in {candidate}")
        a_hits.append(int(row[key]))
        b_hits.append(int(b_index[query_id][key]))
    return a_hits, b_hits


def build_report(
    results: dict[str, Any],
    *,
    baseline: str | None = None,
    candidates: Sequence[str] | None = None,
    k: int = 5,
    samples: int | None = None,
    seed: int | None = None,
    input_label: str | None = None,
) -> dict[str, Any]:
    """Build a report dict from a results JSON already loaded into memory."""
    if k not in TESTABLE_K:
        raise ReportError(f"k must be one of {TESTABLE_K}, got {k!r}")
    configs = results.get("configs")
    if not isinstance(configs, dict) or not configs:
        raise ReportError("input must contain a non-empty 'configs' mapping")
    config_names = list(configs)
    stored_paired = results.get("paired") or {}
    pairs = _resolve_pairs(config_names, stored_paired, baseline, candidates)

    metrics: dict[str, dict[str, float]] = {}
    for name in config_names:
        config = configs[name]
        if not isinstance(config, dict) or "per_query" not in config:
            raise ReportError(f"config {name!r} has no per_query list")
        metrics[name] = compute_metrics(config["per_query"])

    metric = f"recall@{k}"
    if samples is None:
        samples = DEFAULT_SAMPLES
        for a, b in pairs:
            stored = stored_paired.get(f"{a}_vs_{b}", {}).get(metric, {})
            if "bootstrap_samples" in stored:
                samples = int(stored["bootstrap_samples"])
                break
    if samples <= 0:
        raise ReportError(f"samples must be positive, got {samples!r}")
    if seed is None:
        seed = DEFAULT_SEED

    paired: dict[str, dict[str, Any]] = {}
    for a, b in pairs:
        a_hits, b_hits = _hits_for_pair(
            configs[a]["per_query"], configs[b]["per_query"], k, a, b
        )
        paired[f"{a}_vs_{b}"] = {
            metric: {
                **paired_bootstrap(a_hits, b_hits, samples=samples, seed=seed),
                **mcnemar_exact(a_hits, b_hits),
            }
        }

    n_queries = len(configs[pairs[0][0]]["per_query"])
    return {
        "meta": {
            "input": input_label,
            "n_queries": n_queries,
            "metric": metric,
            "bootstrap_samples": samples,
            "seed": seed,
            "pairs": [{"baseline": a, "candidate": b} for a, b in pairs],
        },
        "metrics": metrics,
        "paired": paired,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a report dict as a Markdown document with metric and paired tables."""
    meta = report["meta"]
    lines: list[str] = ["# RAG retrieval report", ""]
    if meta.get("input"):
        lines.append(f"- Input: `{meta['input']}`")
    lines.append(f"- Queries: {meta['n_queries']}")
    lines.append(
        f"- Paired metric: `{meta['metric']}`; bootstrap samples: "
        f"{meta['bootstrap_samples']}; seed: {meta['seed']}"
    )
    lines += ["", "## Retrieval metrics", ""]
    lines.append("| Config | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, metrics in report["metrics"].items():
        cells = " | ".join(f"{metrics[key]:.4f}" for key in METRIC_KEYS)
        lines.append(f"| {name} | {cells} |")

    lines += ["", "## Paired comparisons", ""]
    lines.append(
        "| Baseline | Candidate | Metric | Δ (B − A) | 95% CI | A-only | B-only | "
        "Discordant | McNemar p (exact) |"
    )
    lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for pair_meta, (_, per_metric) in zip(meta["pairs"], report["paired"].items()):
        baseline = pair_meta["baseline"]
        candidate = pair_meta["candidate"]
        for metric, stat in per_metric.items():
            lo, hi = stat["ci95"]
            lines.append(
                f"| {baseline} | {candidate} | {metric} | {stat['delta']:+.4f} | "
                f"[{lo:.4f}, {hi:.4f}] | {stat['a_only']} | {stat['b_only']} | "
                f"{stat['discordant']} | {stat['p_value']:.6g} |"
            )
    lines += [
        "",
        "Δ is candidate minus baseline. The 95% CI is a percentile paired bootstrap "
        "over queries; McNemar's test is two-sided exact on the discordant pairs. "
        "Full-precision values are in the JSON output.",
        "",
    ]
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute RAG retrieval metrics and paired statistics from per-query results "
            "JSON (no model or dataset required)."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="per-query results JSON")
    parser.add_argument("--out-dir", type=Path, default=None, help="write rag_report.md and rag_report.json here")
    parser.add_argument("--markdown-out", type=Path, default=None, help="write the Markdown report to this file")
    parser.add_argument("--json-out", type=Path, default=None, help="write the JSON report to this file")
    parser.add_argument("--baseline", default=None, help="baseline config name (default: from recorded pairs)")
    parser.add_argument("--candidate", action="append", default=None, help="candidate config name; repeatable")
    parser.add_argument("--k", type=int, default=5, choices=TESTABLE_K, help="Recall@K for paired tests")
    parser.add_argument("--samples", type=int, default=None, help="bootstrap samples")
    parser.add_argument("--seed", type=int, default=None, help="bootstrap seed")
    parser.add_argument("--quiet", action="store_true", help="do not print Markdown to stdout")
    args = parser.parse_args(argv)

    try:
        results = json.loads(args.input.read_text(encoding="utf-8"))
    except OSError as exc:
        parser.error(f"cannot read input {args.input}: {exc}")
    except json.JSONDecodeError as exc:
        parser.error(f"input {args.input} is not valid JSON: {exc}")
    try:
        report = build_report(
            results,
            baseline=args.baseline,
            candidates=args.candidate,
            k=args.k,
            samples=args.samples,
            seed=args.seed,
            input_label=str(args.input),
        )
    except ReportError as exc:
        parser.error(str(exc))

    markdown = render_markdown(report)
    json_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out_dir is not None:
        _write_text(args.out_dir / "rag_report.md", markdown)
        _write_text(args.out_dir / "rag_report.json", json_text)
    if args.markdown_out is not None:
        _write_text(args.markdown_out, markdown)
    if args.json_out is not None:
        _write_text(args.json_out, json_text)
    if not args.quiet:
        print(markdown, end="")


if __name__ == "__main__":
    main()
