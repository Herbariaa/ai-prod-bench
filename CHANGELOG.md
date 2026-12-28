# Changelog

## Unreleased

- [x] Run CUDA and TensorRT benchmarks on an RTX 4090 24GB and commit `results/cuda_results_rtx4090.json` + `results/tensorrt_results_rtx4090.json` (#1): CUDA 655.61 ms → 3.4367 ms (190.77×), FP16 p50 0.022656 ms vs FP32 0.026880 ms, AUC 0.890902 → 0.890907; synthetic harness, not production reference.

## v0.3.0 — 2026-12-28

- Added `prodbench-rag-report` CLI (`prodbench/rag/report.py`): recomputes Recall@1/3/5, MRR and nDCG@5 from per-query results JSON, runs the paired bootstrap 95% CI for the Recall@K delta and the exact two-sided McNemar test, and outputs Markdown tables plus JSON (#3).
- The default invocation reproduces every metric and paired statistic in `results/rag_results.json` exactly; supports `--baseline` / `--candidate`, `--k`, `--samples`, `--seed`, `--out-dir`, `--markdown-out`, `--json-out`.
- 10 new unit tests for the report CLI; CI smoke-runs it on the committed results.
- Recorded the RTX 3070 vLLM serving results in the README and updated the serving status (#6, results from PR #8).

## v0.2.0 — 2026-12-27

- Run CUDA and TensorRT benchmarks on an RTX 3070 (sm_86) and commit results JSON (#4, PR #5 by @linox1953).
- Add vLLM serving benchmark harness (TTFT / TPOT / throughput) (#2).

## v0.1.0 — 2026-12-26

- Initial public release: synthetic benchmark harnesses for CUDA asset backtest (CPU reference checked in; GPU results pending), TensorRT FP16 risk MLP (ONNX baseline checked in; TensorRT results pending), and Chinese RAG retrieval with BGE + bge-reranker (200 synthetic queries, 400 chunks, paired bootstrap CI and McNemar test).
