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
> runs reproduce the exact production values. CUDA and TensorRT were measured on
> an RTX 3070 8GB (`sm_86`) by a collaborator ([#5](https://github.com/Herbariaa/ai-prod-bench/pull/5));
> the production reference was an RTX 4090 24GB workload, so the numbers are not
> directly comparable.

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

### CUDA backtest (measured on RTX 3070 8GB)

`results/cuda_results.json`: 100,000 assets × 2,520 days × 4 factors,
single-thread C++ CPU reference vs one fused CUDA kernel. RTX 3070 8GB (`sm_86`),
CUDA 12.8.61, driver 595.112.07:

| CPU median | CUDA median | speedup | max_abs_diff |
| ---: | ---: | ---: | ---: |
| 412.17 ms | 5.905 ms | 69.80× | 4.17e-6 |

The M4 Pro CPU-only reference is still available in `results/cuda_cpu_full.json`
(`cuda: null`). The 69.80× number is the synthetic single-thread-CPU-vs-GPU
speedup on this harness; it is **not** the production RTX 4090 15min→2min (7.5×)
result and the two should not be compared as equivalent.

### TensorRT FP16 risk MLP (measured on RTX 3070 8GB)

`results/tensorrt_results.json`: synthetic 64→128→64→1 MLP, 20,000 samples,
batch=32, TensorRT 10.13.3.9, PyTorch 2.11.0+cu128:

| Precision | AUC | p50 latency | p95 latency |
| --- | ---: | ---: | ---: |
| FP32 | 0.890829 | 0.02256 ms | 0.02867 ms |
| FP16 | 0.890829 | 0.022528 ms | 0.02992 ms |

`auc_delta` is 0.0 and `latency_speedup` is 1.0014×. For this tiny MLP at
batch=32 the measurement is dominated by kernel launch / event-timing overhead,
so FP16 shows almost no latency change here; that does not say much about
larger models or batches. The production 8.5ms→4.2ms result is a different
model and measurement, and is not reproduced by this synthetic proxy.

The ONNX FP32 baseline remains in `results/tensorrt_export_metrics.json`
(FP32 AUC 0.8908, ONNX Runtime max abs diff 1.19e-7).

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

## vLLM serving benchmark (harness included; RTX 3070 run pending)

`prodbench.serving.benchmark` benchmarks any OpenAI-compatible `/v1/chat/completions`
server with SSE streaming (vLLM included). It uses only the Python standard
library and reports per concurrency level: TTFT P50/P95, TPOT P50/P95, latency,
output tokens/s and requests/s.

```bash
python -m prodbench.serving.benchmark \
  --config configs/serving.json --out results/serving_results.json
```

See [docs/RTX3070_SERVING_RUNBOOK.md](docs/RTX3070_SERVING_RUNBOOK.md) and
Issue #6 for the RTX 3070 run (Qwen2.5-0.5B-Instruct). No serving numbers are
checked in until that run is completed.

## Evidence status

| Area | In this repository | Status |
| --- | --- | --- |
| RAG retrieval (BM25 / BGE dense / RRF / bge-reranker) | code, synthetic data, `results/rag_results.json` | measured on this machine (MPS); synthetic corpus |
| CUDA backtest | `results/cuda_results.json`: RTX 3070 8GB, CPU 412.17 ms → CUDA 5.905 ms, 69.80×, `max_abs_diff` 4.17e-6 | measured on RTX 3070 (`sm_86`) |
| TensorRT FP16 risk MLP | `results/tensorrt_results.json`: FP32/FP16 p50 ≈0.0225 ms, AUC 0.890829, `latency_speedup` 1.0014× | measured on RTX 3070 (`sm_86`) |
| vLLM serving (TTFT / TPOT / throughput) | `prodbench/serving/benchmark.py`, `configs/serving.json`, mock-server tests | harness ready; **RTX 3070 result pending** (Issue #6) |
| LoRA/QLoRA, OCR/layout parsing, Milvus/FAISS, Elasticsearch, Kubernetes, Prometheus/Grafana | not part of this repository | production-only experience or study notes; no public measured results here |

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
results/       measured CPU / RAG / RTX 3070 GPU results (see results/README.md)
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
