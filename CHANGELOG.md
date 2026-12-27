# Changelog

## Unreleased

- [x] Run CUDA and TensorRT benchmarks on an RTX 3070 (sm_86) and commit results JSON (#4, PR #5 by @linox1953)
- [ ] Run CUDA and TensorRT benchmarks on an RTX 4090 and commit results JSON (#1)
- [x] Add vLLM serving benchmark harness (TTFT / TPOT / throughput) (#2)
- [ ] Run vLLM serving benchmark on RTX 3070 and commit results JSON (#6)
- [ ] Add CLI report for paired bootstrap CI and McNemar test (#3)

## v0.1.0 — 2026-12-26

- Initial public release: synthetic benchmark harnesses for CUDA asset backtest (CPU reference checked in; GPU results pending), TensorRT FP16 risk MLP (ONNX baseline checked in; TensorRT results pending), and Chinese RAG retrieval with BGE + bge-reranker (200 synthetic queries, 400 chunks, paired bootstrap CI and McNemar test).
