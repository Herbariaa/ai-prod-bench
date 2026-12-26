# Results: what is measured, what is only a production reference

This directory deliberately separates three kinds of numbers.

| File | Status | Meaning |
| --- | --- | --- |
| `rag_results.json` | synthetic, measured | 200 synthetic queries / 400 chunks on Apple M4 Pro (MPS). Reproduce with `python -m prodbench.rag.evaluate`. |
| `rag_recall.svg` / `.png` | generated from above | Chart for the RAG result table. |
| `cuda_cpu_full.json` | synthetic, measured (CPU only) | 100,000 assets × 2,520 days × 4 factors, single-thread C++ CPU reference. `cuda` is `null` because this repo was prepared on a Mac without an NVIDIA GPU. |
| `tensorrt_export_metrics.json` | synthetic, measured (ONNX FP32 baseline) | 64→128→64→1 MLP, 20,000 synthetic samples; AUC of the NumPy/sklearn FP32 reference and ONNX Runtime parity. No TensorRT latency is claimed. |
| `cuda_results.json` | produced on an NVIDIA GPU | Run `python -m prodbench.cuda.benchmark --device cuda`. Not checked in. |
| `tensorrt_results.json` | produced on an NVIDIA GPU | Run `python -m prodbench.tensorrt.benchmark`. Not checked in. |

The production numbers in the resume (CUDA 15min→2min, TensorRT 8.5ms→4.2ms and
AUC 0.892→0.891, RAG Recall@5 0.72→0.86) are **reference results from company
projects**. They are not copied into the JSON files above as if this synthetic
harness had reproduced them.
