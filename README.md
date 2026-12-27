# ai-prod-bench

[![ci](https://github.com/Herbariaa/ai-prod-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Herbariaa/ai-prod-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Public, synthetic benchmark harnesses for three production AI metrics:

| # | Production reference (anonymized) | Public harness |
| --- | --- | --- |
| 1 | CUDA asset backtest: **15min → 2min (7.5×)** on one RTX 4090 24GB; peak VRAM 18GB → 9GB | Fused CUDA kernel vs C++ CPU reference on 100,000 assets × 2,520 days × 4 factors |
| 2 | TensorRT FP16 risk MLP: **8.5ms → 4.2ms** at batch=32; AUC **0.892 → 0.891** | 64→128→64→1 MLP, ONNX export, FP32/FP16 TensorRT engine, latency + AUC |
| 3 | Chinese RAG reranking: **Recall@5 0.72 → 0.86** on 200 human-labeled queries; P99 180ms | 200 synthetic queries / 400 chunks; BM25, BGE-small-zh, RRF, bge-reranker-base; paired CI + McNemar |

> **Read this first.** The production numbers are company results and are not
> reproducible from this repository (private code and data). This repo provides
> **same-methodology synthetic benchmarks**; it does not claim that the synthetic
> runs reproduce the exact production values. The GPU paths are complete and
> documented, but this repository was prepared on an Apple Silicon Mac without
> an NVIDIA GPU, so **no CUDA/TensorRT GPU number is checked in**.

## What is measured here

### RAG retrieval (fully measured on this machine)

200 synthetic Chinese queries over 400 chunks (40 fictional companies × 10
sections). Models: `BAAI/bge-small-zh-v1.5` and `BAAI/bge-reranker-base`.
Device: Apple M4 Pro, MPS.

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | P50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.400 | 0.645 | 0.850 | 0.573 | 0.630 | 0.78 ms |
| Dense (BGE) | 0.435 | 0.680 | 0.885 | 0.594 | 0.661 | 3.83 ms |
| Hybrid (RRF) | 0.425 | 0.685 | 0.885 | 0.593 | 0.658 | 5.43 ms |
| **Hybrid + Rerank** | **0.500** | **0.750** | **0.955** | **0.651** | **0.723** | 95.80 ms |

Paired Recall@5 change (hybrid → hybrid + rerank): **+0.070**, 95% bootstrap CI
**[0.035, 0.110]**, exact McNemar **p = 0.00052** (1 query lost, 15 gained).
Reranking costs about 90ms P50 on this device — that is the trade-off, not a
free win.

![RAG retrieval results](results/rag_recall.svg)

### CUDA CPU reference (GPU path not run here)

`results/cuda_cpu_full.json`: 100,000 assets × 2,520 days × 4 factors,
single-thread C++ reference = **257.48ms median** on the M4 Pro. `cuda` is
`null`; run `scripts/run_gpu.sh` on an RTX 4090 to fill it.

### TensorRT ONNX baseline (TensorRT path not run here)

`results/tensorrt_export_metrics.json`: synthetic 64→128→64→1 MLP, 20,000 samples,
FP32 AUC **0.8908**, ONNX Runtime max abs diff **1.19e-7**. No TensorRT latency
is claimed until the GPU script runs.

## Quick start

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev,rag]"

pytest
python -m prodbench.rag.generate --out data
python -m prodbench.rag.evaluate --config configs/rag.json --out results/rag_results.json
python scripts/plot_rag.py

make -C cuda cpu
python -m prodbench.cuda.benchmark --device cpu --config configs/cuda.json
python -m prodbench.tensorrt.export --config configs/tensorrt.json --out artifacts
```

## NVIDIA GPU reproduction

```bash
pip install -r requirements-gpu.txt
bash scripts/run_gpu.sh
```

This builds `cuda/libbacktest_cuda.so` (default `ARCH=sm_89` for RTX 4090),
records `results/cuda_results.json`, builds TensorRT FP32/FP16 engines, and
records `results/tensorrt_results.json`. See [cuda/README.md](cuda/README.md)
and [tensorrt/README.md](tensorrt/README.md) for the exact fields. For an RTX 3070 (sm_86) run, follow [docs/RTX3070_RUNBOOK.md](docs/RTX3070_RUNBOOK.md) and Issue #4.

## Evidence status

| Area | In this repository | Status |
| --- | --- | --- |
| RAG retrieval (BM25 / BGE dense / RRF / bge-reranker) | code, synthetic data, `results/rag_results.json` | measured on this machine (MPS); synthetic corpus |
| CUDA backtest | C++ CPU reference measured; CUDA kernel, host wrapper and run script | GPU path not run here (`cuda: null`) |
| TensorRT FP16 risk MLP | ONNX export + FP32 baseline measured; TensorRT build/benchmark scripts | GPU path not run here (no TensorRT latency numbers) |
| vLLM serving, LoRA/QLoRA, OCR/layout parsing, Milvus/FAISS, Elasticsearch, Kubernetes, Prometheus/Grafana | not part of this repository | production-only experience or study notes; no public measured results here |

## Why synthetic?

- Company code, model weights, documents and queries cannot be published.
- A reproducible benchmark needs a fixed dataset and a fixed measurement
  protocol; synthetic data gives both.
- The transferable part is the **method**: fused/coalesced kernels and parity
  checks, FP16 latency plus AUC regression, and paired retrieval evaluation with
  confidence intervals.

The full mapping is in [docs/methodology.md](docs/methodology.md). The short
version: **production numbers are references; synthetic numbers are measured;
GPU numbers are produced only by the GPU script.**

## Repository layout

```text
prodbench/
  cuda/        CUDA kernel + C++ CPU reference + ctypes benchmark
  tensorrt/    sklearn MLP → ONNX → TensorRT FP32/FP16 benchmark
  rag/         synthetic corpus, BM25/dense/RRF/rerank evaluation
cuda/          backtest_kernel.cu, backtest_cpu.cpp, Makefile
configs/       fixed seeds and workload sizes
data/          generated RAG corpus/queries/qrels
results/       measured CPU/RAG results; GPU results are generated, not checked in
docs/          methodology and production-vs-synthetic mapping
tests/         CPU-only tests (CUDA CPU path, ONNX export, RAG metrics)
```

## Limitations

- RAG corpus is synthetic, clean and small; absolute Recall@5 is higher than
  production. The paired rerank gain is the result to inspect.
- The CUDA harness does not reproduce the production host-to-device volume or
  CPU baseline; it isolates the fused-kernel/coalesced-access path.
- The TensorRT model is a synthetic proxy, not the company risk model.
- No LLM answer generation or answer-level faithfulness evaluation is included.

## License

MIT © 2026 Chenglin Du
