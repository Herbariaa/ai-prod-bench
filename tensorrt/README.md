# TensorRT FP16 risk-MLP benchmark

This is a synthetic proxy for the production model described in the case study:
**64-dim feature MLP, batch=32, FP16 latency 8.5ms → 4.2ms, AUC 0.892 → 0.891**.
The company model and test set are not public.

## What is here

`prodbench.tensorrt.export` trains a 64→128→64→1 ReLU MLP on 20,000 synthetic
samples, exports it to ONNX, and records the FP32 NumPy/sklearn AUC. The checked-in
`results/tensorrt_export_metrics.json` shows an AUC of about 0.891 and an ONNX
Runtime parity error below `1e-6`.

`prodbench.tensorrt.benchmark` builds FP32 and FP16 TensorRT engines from the
ONNX file, runs batch=32 latency with CUDA events, and computes AUC on the same
test set. It requires TensorRT 10+ and an NVIDIA GPU.

## Run on an NVIDIA GPU

```bash
pip install -r requirements-gpu.txt
python -m prodbench.tensorrt.export --config configs/tensorrt.json --out artifacts
python -m prodbench.tensorrt.benchmark \
  --config configs/tensorrt.json --out results/tensorrt_results.json
```

The output includes:

- `engines.fp32.latency` and `engines.fp16.latency` (`p50_ms`, `p95_ms`, `qps`);
- `engines.fp32.auc` and `engines.fp16.auc`;
- `auc_delta` and `latency_speedup`;
- the GPU name, PyTorch version and TensorRT version.

The engine build time is excluded from the per-call latency. AUC is computed on
the same synthetic test set for both precisions.

## What this benchmark does not reproduce

The synthetic MLP is not the company model, and its AUC is not evidence about
the production model. The public result is a **methodology reproduction**: ONNX
export, FP16 engine, latency distribution and AUC regression on one fixed test
set.
