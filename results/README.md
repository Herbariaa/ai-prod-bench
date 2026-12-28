# Results: what is measured, what is only a production reference

This directory deliberately separates three kinds of numbers.

| File | Status | Meaning |
| --- | --- | --- |
| `rag_results.json` | synthetic, measured | 200 synthetic queries / 400 chunks on Apple M4 Pro (MPS). Reproduce with `python -m prodbench.rag.evaluate`. |
| `rag_recall.svg` / `.png` | generated from above | Chart for the RAG result table. |
| `cuda_cpu_full.json` | synthetic, measured (CPU only) | 100,000 assets × 2,520 days × 4 factors, single-thread C++ CPU reference on Apple M4 Pro. `cuda` is `null` (CPU-only run). |
| `tensorrt_export_metrics.json` | synthetic, measured (ONNX FP32 baseline) | 64→128→64→1 MLP, 20,000 synthetic samples; AUC of the NumPy/sklearn FP32 reference and ONNX Runtime parity. No TensorRT latency is claimed. |
| `cuda_results.json` | synthetic, measured on NVIDIA GPU | RTX 3070 8GB (`sm_86`), CUDA 12.8.61: CPU 412.17 ms → CUDA 5.905 ms, 69.80×, `max_abs_diff` 4.17e-6. Contributed in PR #5. |
| `tensorrt_results.json` | synthetic, measured on NVIDIA GPU | RTX 3070 8GB (`sm_86`), TensorRT 10.13.3.9: FP32 p50 0.02256 ms / FP16 p50 0.022528 ms, AUC 0.890829 for both, `latency_speedup` 1.0014×. Contributed in PR #5. |
| `cuda_results_rtx4090.json` | synthetic, measured on NVIDIA GPU | RTX 4090 24GB, CUDA 12.4.131: CPU 655.61 ms → CUDA 3.4367 ms, 190.77×, `max_abs_diff` 4.17e-6, `status: ok`. |
| `tensorrt_results_rtx4090.json` | synthetic, measured on NVIDIA GPU | RTX 4090 24GB, TensorRT 10.0.1: FP32 p50 0.026880 ms / FP16 p50 0.022656 ms, AUC 0.890902 → 0.890907, `auc_delta` 4.75e-6, `latency_speedup` 1.1864×. |

The production numbers (CUDA 15min→2min, TensorRT 8.5ms→4.2ms and
AUC 0.892→0.891, RAG Recall@5 0.72→0.86) are **reference results from company
projects**. They are not copied into the JSON files above as if this synthetic
harness had reproduced them.
