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
> runs reproduce the exact production values. The original CUDA, TensorRT and vLLM
> serving results were measured on an RTX 3070 8GB (`sm_86`) by a collaborator
> ([#5](https://github.com/Herbariaa/ai-prod-bench/pull/5),
> [#8](https://github.com/Herbariaa/ai-prod-bench/pull/8)). The CUDA and TensorRT
> harnesses were also actually run on an RTX 4090 24GB on 2026-12-29
> (`results/*_rtx4090.json`); they are still synthetic harness numbers, not the
> production 15min→2min / 8.5ms→4.2ms results, and are not directly comparable.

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

### Report CLI (no model or dataset needed)

`prodbench-rag-report` rebuilds the tables above from the per-query rows in a
results JSON, without loading an embedding model or the corpus:

```bash
prodbench-rag-report --input results/rag_results.json --out-dir reports
```

It prints the Markdown tables to stdout and, with `--out-dir`, writes
`rag_report.md` and `rag_report.json`. The JSON contains a metrics table for
every config plus the paired Recall@K delta, paired bootstrap 95% CI, the
A-only / B-only / discordant counts and the exact two-sided McNemar p value.
By default it uses the pairs recorded under `paired` in the input, `Recall@5`,
2000 bootstrap samples and seed 20261227, which reproduces every value in
`results/rag_results.json` exactly. Use `--baseline` / `--candidate` (repeatable)
to compare other configs, `--k {1,3,5}` to test another Recall@K, and
`--samples` / `--seed` to change the bootstrap. `--markdown-out` and `--json-out`
write individual files; `--quiet` suppresses stdout.

The report code lives in `prodbench/rag/report.py` and works on any results JSON
with `configs.<name>.per_query` rows containing `query_id` and `hit@k` fields.
Rows from baseline and candidate are aligned by `query_id`; missing, duplicate or
non-binary hit values are rejected with a clear error.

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

### RTX 4090 24GB rerun (CUDA + TensorRT, synthetic harness)

The same CUDA and TensorRT harnesses were rerun on an AutoDL single-card RTX
4090 24GB: Linux 5.15.0, glibc 2.35, NVIDIA driver 580.105.08, CUDA toolkit
12.4.131, PyTorch 2.5.1+cu124, Python 3.12.3, NumPy 2.1.3. Raw outputs are in
`results/cuda_results_rtx4090.json` and `results/tensorrt_results_rtx4090.json`;
the RTX 3070 files above are left untouched.

CUDA backtest (`configs/cuda.json`, 100,000 assets × 2,520 days × 4 factors):

| Device | CPU median | CUDA median | speedup | max_abs_diff | status |
| --- | ---: | ---: | ---: | ---: | --- |
| RTX 4090 24GB | 655.61 ms | 3.4367 ms | 190.77× | 4.17e-6 | ok |

TensorRT risk MLP (`configs/tensorrt.json`, batch=32, 200 warmup / 1000
iterations, TensorRT 10.0.1):

| Precision | AUC | p50 latency | p95 latency |
| --- | ---: | ---: | ---: |
| FP32 | 0.890902 | 0.026880 ms | 0.028482 ms |
| FP16 | 0.890907 | 0.022656 ms | 0.023552 ms |

`auc_delta` is 4.75e-6 and `latency_speedup` is 1.1864× (FP16 vs FP32) on this
proxy MLP. The CUDA parity check (`max_abs_diff` 4.17e-6 against the C++ CPU
reference) passes on the 4090. Neither the 190.77× nor the 1.1864× is the
production result: the production CUDA backtest reports 7.5× and the production
TensorRT model reports 8.5ms→4.2ms with AUC 0.892→0.891 — different data, model
and measurement.

## Quick start

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev,rag]"

pytest
python -m prodbench.rag.generate --out data
python -m prodbench.rag.evaluate --config configs/rag.json --out results/rag_results.json
prodbench-rag-report --input results/rag_results.json --out-dir reports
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

## vLLM serving benchmark (measured on RTX 3070 8GB)

`prodbench.serving.benchmark` benchmarks any OpenAI-compatible `/v1/chat/completions`
server with SSE streaming (vLLM included). It uses only the Python standard
library and reports per concurrency level: TTFT P50/P95, TPOT P50/P95, latency,
output tokens/s and requests/s.

```bash
python -m prodbench.serving.benchmark \
  --config configs/serving.json --out results/serving_results.json
```

`results/serving_results.json`: RTX 3070 8GB Linux host, Qwen2.5-0.5B-Instruct,
8 requests per level, 8/8 successful with 0 errors at every level:

| Concurrency | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | Output tokens/s | Requests/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.53 ms | 9.13 ms | 3.68 ms | 3.74 ms | 265.8 | 4.15 |
| 4 | 14.57 ms | 17.21 ms | 3.81 ms | 3.82 ms | 999.6 | 15.62 |
| 8 | 25.60 ms | 26.10 ms | 3.89 ms | 3.93 ms | 1882.3 | 29.41 |

These are synthetic single-node measurements on a 0.5B model and a short
workload (64 max output tokens); they are not a production serving claim. See
[docs/RTX3070_SERVING_RUNBOOK.md](docs/RTX3070_SERVING_RUNBOOK.md) for the run
procedure.

## Evidence status

| Area | In this repository | Status |
| --- | --- | --- |
| RAG retrieval (BM25 / BGE dense / RRF / bge-reranker) | code, synthetic data, `results/rag_results.json` | measured on this machine (MPS); synthetic corpus |
| CUDA backtest | `results/cuda_results.json`: RTX 3070 8GB, CPU 412.17 ms → CUDA 5.905 ms, 69.80×, `max_abs_diff` 4.17e-6 | measured on RTX 3070 (`sm_86`) |
| TensorRT FP16 risk MLP | `results/tensorrt_results.json`: FP32/FP16 p50 ≈0.0225 ms, AUC 0.890829, `latency_speedup` 1.0014× | measured on RTX 3070 (`sm_86`) |
| CUDA backtest (RTX 4090 rerun) | `results/cuda_results_rtx4090.json`: CPU 655.61 ms → CUDA 3.4367 ms, 190.77×, `max_abs_diff` 4.17e-6, `status: ok` | measured on RTX 4090 24GB, synthetic harness |
| TensorRT FP16 risk MLP (RTX 4090 rerun) | `results/tensorrt_results_rtx4090.json`: FP32 p50 0.026880 ms / FP16 p50 0.022656 ms, AUC 0.890902 → 0.890907, `latency_speedup` 1.1864× | measured on RTX 4090 24GB, synthetic harness |
| vLLM serving (TTFT / TPOT / throughput) | `results/serving_results.json`: concurrency 1→8, TTFT p50 8.53→25.60 ms, output tokens/s 265.8→1882.3 | measured on RTX 3070 (`sm_86`); synthetic workload |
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
