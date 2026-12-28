# Methodology: production reference vs synthetic reproduction

The goal of this repository is not to pretend that a public synthetic dataset is
the company's private workload. It is to make the **measurement protocol** and
the engineering decisions reproducible, so that a reader can run the same code
and see what each change buys on a known workload.

| Metric | Production reference (anonymized) | Synthetic harness here | What transfers |
| --- | --- | --- | --- |
| CUDA asset backtest | 15min → 2min (7.5×) on one RTX 4090 24GB; peak VRAM 18GB → 9GB; relative error < 1e-6 | RTX 3070 8GB: CPU 412.17 ms → CUDA 5.905 ms (69.80×), `max_abs_diff` 4.17e-6; RTX 4090 24GB rerun: CPU 655.61 ms → CUDA 3.4367 ms (190.77×), `max_abs_diff` 4.17e-6, `status: ok`; 100,000 assets × 2,520 days × 4 factors; same outputs: value, max drawdown, annualized volatility | Coalesced `[T, N]` layout, per-asset register reuse, fused one-pass metrics, CPU/CUDA parity. The production H2D volume, data complexity and CPU baseline are not reproduced. |
| TensorRT risk MLP | 8.5ms → 4.2ms at batch=32, FP16; AUC 0.892 → 0.891 | RTX 3070 8GB: FP32 p50 0.02256 ms, FP16 p50 0.022528 ms, AUC 0.890829 for both, `latency_speedup` 1.0014×; RTX 4090 24GB rerun (TensorRT 10.0.1): FP32 p50 0.026880 ms, FP16 p50 0.022656 ms, AUC 0.890902 → 0.890907, `latency_speedup` 1.1864×; 64→128→64→1 synthetic MLP, batch=32 | ONNX export path, dynamic-batch profile, FP16 flag, per-call CUDA-event timing, AUC regression. The model weights and test set are synthetic. |
| Chinese RAG reranking | Recall@5 0.72 → 0.86 on 200 human-labeled queries; P99 180ms | 200 programmatically generated queries over 400 chunks; BM25, BGE-small-zh-v1.5, RRF hybrid, bge-reranker-base; paired bootstrap CI and exact McNemar test | The evaluation protocol, the rerank/latency trade-off, and the failure analysis. The corpus, queries and absolute scores are synthetic. |

## Rules

1. **No invented GPU numbers.** The checked-in `results/cuda_results.json` and
   `results/tensorrt_results.json` were produced by actually running the scripts
   on an RTX 3070 8GB (`sm_86`, CUDA 12.8.61, TensorRT 10.13.3.9) in PR #5.
   `results/cuda_results_rtx4090.json` and `results/tensorrt_results_rtx4090.json`
   were produced by actually running the same harnesses on an RTX 4090 24GB
   (CUDA 12.4.131, TensorRT 10.0.1). The earlier CPU-only run
   (`cuda_cpu_full.json`, `"cuda": null`) and ONNX FP32 baseline
   (`tensorrt_export_metrics.json`) are kept for comparison. The 4090 rerun is
   synthetic and does not reproduce or replace the production reference numbers.
2. **Synthetic data is labelled.** RAG documents, CUDA loadings/factors and the
   risk MLP dataset are generated from fixed seeds. They are not company data
   and must not be used for investment or credit decisions.
3. **Report the paired difference, not just two rounded averages.** For RAG the
   repository reports a 95% bootstrap CI and an exact McNemar test for the
   Recall@5 change. The 200-query sample is still small.
4. **Keep the latency context.** RAG latency includes query encoding, retrieval
   and reranking on the stated device. TensorRT latency uses CUDA events around
   one engine execution and reports P50/P95; engine build time is excluded.
5. **Do not hide the costs.** Reranking improves recall but adds latency; FP16
   can change scores; a GPU speedup depends on the CPU baseline and the amount
   of data copied over PCIe.

## Reproduce

```bash
# CPU / Apple Silicon
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev,rag]"
pytest
python -m prodbench.rag.evaluate --config configs/rag.json --out results/rag_results.json
python scripts/plot_rag.py
make -C cuda cpu
python -m prodbench.cuda.benchmark --device cpu --config configs/cuda.json
python -m prodbench.tensorrt.export --config configs/tensorrt.json --out artifacts

# NVIDIA GPU
bash scripts/run_gpu.sh
```

The exact GPU, CUDA, TensorRT and Python versions are recorded in each result
file when the GPU scripts run.
