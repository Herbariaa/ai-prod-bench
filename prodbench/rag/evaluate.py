from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .generate import read_jsonl, write_dataset


def tokenize(text: str) -> list[str]:
    import jieba

    jieba.setLogLevel(logging.WARNING)
    text = text.lower()
    words = [w.strip() for w in jieba.lcut(text) if w.strip()]
    compact = re.sub(r"\s+", "", text)
    bigrams = [compact[i : i + 2] for i in range(len(compact) - 1)]
    return words + bigrams


class BM25Index:
    def __init__(self, chunk_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.chunk_ids = chunk_ids
        self.k1 = k1
        self.b = b
        self.tfs = [Counter(tokenize(text)) for text in texts]
        self.doc_len = np.array([sum(tf.values()) for tf in self.tfs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean())
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for idx, tf in enumerate(self.tfs):
            for term, count in tf.items():
                self.postings[term].append((idx, count))
                df[term] += 1
        n = len(texts)
        self.idf = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, k: int) -> list[str]:
        scores = np.zeros(len(self.chunk_ids), dtype=np.float64)
        qtf = Counter(tokenize(query))
        for term, qcount in qtf.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in self.postings[term]:
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                scores[idx] += qcount * idf * tf * (self.k1 + 1.0) / denom
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.chunk_ids[int(i)] for i in order]


class DenseIndex:
    def __init__(self, chunk_ids: list[str], texts: list[str], model_name: str, device: str):
        from sentence_transformers import SentenceTransformer

        self.chunk_ids = chunk_ids
        self.model = SentenceTransformer(model_name, device=device)
        self.embeddings = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        self._has_query_prompt = bool(
            getattr(self.model, "prompts", None)
            and "query" in self.model.prompts
        )

    def _encode_query(self, query: str) -> np.ndarray:
        kwargs: dict[str, Any] = {
            "normalize_embeddings": True,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        if self._has_query_prompt:
            kwargs["prompt_name"] = "query"
        return self.model.encode([query], **kwargs)[0]

    def search(self, query: str, k: int) -> list[str]:
        q = self._encode_query(query)
        scores = self.embeddings @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.chunk_ids[int(i)] for i in order]


class Reranker:
    def __init__(self, model_name: str, device: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, candidates: list[str], texts: dict[str, str], k: int) -> list[str]:
        pairs = [(query, texts[chunk_id]) for chunk_id in candidates]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")[:k]
        return [candidates[int(i)] for i in order]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))


def hit_at_k(ranked: list[str], relevant: str, k: int) -> int:
    return int(relevant in ranked[:k])


def reciprocal_rank(ranked: list[str], relevant: str) -> float:
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id == relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: str, k: int) -> float:
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if chunk_id == relevant:
            return 1.0 / math.log2(rank + 1)
    return 0.0


def sync_device(device: str) -> None:
    if device == "cpu":
        return
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def evaluate_config(
    name: str,
    search: Callable[[str, int], list[str]],
    queries: list[dict[str, Any]],
    candidate_k: int,
    device: str,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    latencies: list[float] = []
    for q in queries:
        sync_device(device)
        start = time.perf_counter()
        ranked = search(q["query"], candidate_k)
        sync_device(device)
        latencies.append((time.perf_counter() - start) * 1000.0)
        rank = next(
            (i for i, chunk_id in enumerate(ranked, start=1) if chunk_id == q["chunk_id"]),
            0,
        )
        per_query.append(
            {
                "query_id": q["query_id"],
                "type": q["type"],
                "rank": rank,
                "hit@1": hit_at_k(ranked, q["chunk_id"], 1),
                "hit@3": hit_at_k(ranked, q["chunk_id"], 3),
                "hit@5": hit_at_k(ranked, q["chunk_id"], 5),
                "mrr": reciprocal_rank(ranked, q["chunk_id"]),
                "ndcg@5": ndcg_at_k(ranked, q["chunk_id"], 5),
            }
        )
    return {
        "name": name,
        "metrics": {
            "recall@1": float(np.mean([x["hit@1"] for x in per_query])),
            "recall@3": float(np.mean([x["hit@3"] for x in per_query])),
            "recall@5": float(np.mean([x["hit@5"] for x in per_query])),
            "mrr": float(np.mean([x["mrr"] for x in per_query])),
            "ndcg@5": float(np.mean([x["ndcg@5"] for x in per_query])),
        },
        "latency_ms": {
            "mean": float(np.mean(latencies)),
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
        },
        "per_query": per_query,
    }


def paired_bootstrap(
    a: list[int], b: list[int], samples: int = 2000, seed: int = 20261227
) -> dict[str, Any]:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    diff = b_arr - a_arr
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(samples, len(diff)))
    boot = diff[indices].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "bootstrap_samples": samples,
    }


def mcnemar_exact(a: list[int], b: list[int]) -> dict[str, Any]:
    from scipy.stats import binomtest

    a_arr = np.asarray(a, dtype=int)
    b_arr = np.asarray(b, dtype=int)
    b_only = int(((a_arr == 0) & (b_arr == 1)).sum())
    a_only = int(((a_arr == 1) & (b_arr == 0)).sum())
    discordant = a_only + b_only
    p = binomtest(b_only, discordant, 0.5).pvalue if discordant else 1.0
    return {
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "p_value": float(p),
    }


def run(config_path: Path, data_dir: Path, out_path: Path, max_queries: int | None) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not (data_dir / "chunks.jsonl").exists():
        write_dataset(data_dir, int(config.get("n_companies", 40)))
    chunks = read_jsonl(data_dir / "chunks.jsonl")
    queries = read_jsonl(data_dir / "queries.jsonl")
    if max_queries:
        queries = queries[:max_queries]

    chunk_ids = [c["chunk_id"] for c in chunks]
    texts = {c["chunk_id"]: c["text"] for c in chunks}
    text_list = [c["text"] for c in chunks]
    device = resolve_device(config.get("device", "auto"))
    candidate_k = int(config.get("candidate_k", 20))
    rrf_k = int(config.get("rrf_k", 60))

    import torch
    import sentence_transformers

    bm25 = BM25Index(chunk_ids, text_list)
    dense = DenseIndex(
        chunk_ids, text_list, config["embedding_model"], device
    )
    reranker = Reranker(config["reranker_model"], device)

    def hybrid_search(query: str, k: int) -> list[str]:
        b = bm25.search(query, k)
        d = dense.search(query, k)
        return rrf([b, d], k=rrf_k)[:k]

    def make_rerank(base: Callable[[str, int], list[str]]) -> Callable[[str, int], list[str]]:
        def search(query: str, k: int) -> list[str]:
            candidates = base(query, candidate_k)
            return reranker.rerank(query, candidates, texts, k)
        return search

    searches: dict[str, Callable[[str, int], list[str]]] = {
        "bm25": bm25.search,
        "dense": dense.search,
        "hybrid": hybrid_search,
    }
    for base_name in config.get("rerank_configs", ["hybrid"]):
        searches[f"{base_name}_rerank"] = make_rerank(searches[base_name])

    results: dict[str, Any] = {
        "meta": {
            "benchmark": "ai-prod-bench/rag",
            "data": str(data_dir),
            "n_chunks": len(chunks),
            "n_queries": len(queries),
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "embedding_model": config["embedding_model"],
            "reranker_model": config["reranker_model"],
            "device": device,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "synthetic": True,
        },
        "configs": {},
    }

    for name, search in searches.items():
        print(f"evaluating {name} ...", flush=True)
        results["configs"][name] = evaluate_config(
            name, search, queries, candidate_k, device
        )

    hybrid_hits = [x["hit@5"] for x in results["configs"]["hybrid"]["per_query"]]
    for name in results["configs"]:
        if not name.endswith("_rerank"):
            continue
        rerank_hits = [x["hit@5"] for x in results["configs"][name]["per_query"]]
        results.setdefault("paired", {})[f"hybrid_vs_{name}"] = {
            "recall@5": {
                **paired_bootstrap(
                    hybrid_hits,
                    rerank_hits,
                    samples=int(config.get("bootstrap_samples", 2000)),
                    seed=int(config.get("seed", 20261227)),
                ),
                **mcnemar_exact(hybrid_hits, rerank_hits),
            }
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chinese RAG retrieval on the synthetic benchmark.")
    parser.add_argument("--config", default="configs/rag.json", type=Path)
    parser.add_argument("--data", default="data", type=Path)
    parser.add_argument("--out", default="results/rag_results.json", type=Path)
    parser.add_argument("--max-queries", default=None, type=int)
    args = parser.parse_args()
    results = run(args.config, args.data, args.out, args.max_queries)
    print(json.dumps({k: v["metrics"] for k, v in results["configs"].items()}, ensure_ascii=False, indent=2))
    if results.get("paired"):
        print(json.dumps(results["paired"], ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
