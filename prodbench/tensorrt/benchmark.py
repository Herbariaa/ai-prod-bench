from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np


def _build_engine(
    onnx_path: Path,
    n_features: int,
    batch_min: int,
    batch_opt: int,
    batch_max: int,
    fp16: bool,
) -> tuple[Any, str, str]:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        messages = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT failed to parse ONNX:\n" + "\n".join(messages))
    input_name = network.get_input(0).name
    output_name = network.get_output(0).name
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        (batch_min, n_features),
        (batch_opt, n_features),
        (batch_max, n_features),
    )
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build the engine")
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError("TensorRT failed to deserialize the engine")
    return engine, input_name, output_name


def _infer(
    engine: Any,
    input_name: str,
    output_name: str,
    x: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    import torch
    import tensorrt as trt

    context = engine.create_execution_context()
    n_features = x.shape[1]
    outputs = []
    for start in range(0, len(x), batch_size):
        batch = np.ascontiguousarray(x[start : start + batch_size], dtype=np.float32)
        actual = batch.shape[0]
        context.set_input_shape(input_name, (actual, n_features))
        tx = torch.from_numpy(batch).to("cuda")
        tout = torch.empty((actual, 1), device="cuda", dtype=torch.float32)
        context.set_tensor_address(input_name, tx.data_ptr())
        context.set_tensor_address(output_name, tout.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if not context.execute_async_v3(stream_handle=stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        torch.cuda.synchronize()
        outputs.append(tout.cpu().numpy().reshape(-1))
    return np.concatenate(outputs)


def _latency(
    engine: Any,
    input_name: str,
    output_name: str,
    n_features: int,
    batch_size: int,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    import torch

    context = engine.create_execution_context()
    context.set_input_shape(input_name, (batch_size, n_features))
    x = torch.randn((batch_size, n_features), device="cuda", dtype=torch.float32)
    out = torch.empty((batch_size, 1), device="cuda", dtype=torch.float32)
    context.set_tensor_address(input_name, x.data_ptr())
    context.set_tensor_address(output_name, out.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(warmup):
        context.execute_async_v3(stream_handle=stream)
    torch.cuda.synchronize()
    times = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        context.execute_async_v3(stream_handle=stream)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    total_seconds = sum(times) / 1000.0
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(np.mean(times)),
        "qps": float(batch_size * iterations / total_seconds),
        "batch_size": batch_size,
        "iterations": iterations,
        "warmup": warmup,
    }


def run(config_path: Path, out_path: Path) -> dict[str, Any]:
    import torch
    import tensorrt as trt
    from sklearn.metrics import roc_auc_score

    config = json.loads(config_path.read_text(encoding="utf-8"))
    onnx_path = Path(config.get("onnx_path", "artifacts/risk_mlp.onnx"))
    test_data_path = Path(config.get("test_data_path", "artifacts/test_data.npz"))
    n_features = int(config.get("n_features", 64))
    batch_size = int(config.get("batch_size", 32))
    warmup = int(config.get("warmup", 200))
    iterations = int(config.get("iterations", 1000))
    data = np.load(test_data_path)
    x_test = data["x_test"].astype(np.float32)
    y_test = data["y_test"]
    proba_numpy = data["proba_numpy"].astype(np.float64)

    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT benchmark requires a CUDA GPU")
    torch.cuda.init()
    results: dict[str, Any] = {
        "meta": {
            "benchmark": "ai-prod-bench/tensorrt",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "tensorrt": trt.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "synthetic": True,
            "note": "Synthetic risk-MLP proxy; production 8.5ms->4.2ms and AUC 0.892->0.891 are separate company results.",
        },
        "config": {
            "onnx_path": str(onnx_path),
            "batch_size": batch_size,
            "warmup": warmup,
            "iterations": iterations,
            "n_features": n_features,
        },
        "engines": {},
        "baseline_numpy_auc": float(roc_auc_score(y_test, proba_numpy)),
    }
    for label, fp16 in (("fp32", False), ("fp16", bool(config.get("fp16", True)))):
        if label == "fp16" and not fp16:
            continue
        engine, input_name, output_name = _build_engine(
            onnx_path,
            n_features,
            batch_min=1,
            batch_opt=batch_size,
            batch_max=256,
            fp16=fp16,
        )
        proba = _infer(engine, input_name, output_name, x_test, batch_size=256)
        results["engines"][label] = {
            "auc": float(roc_auc_score(y_test, proba)),
            "latency": _latency(
                engine, input_name, output_name, n_features, batch_size, warmup, iterations
            ),
        }
    if "fp16" in results["engines"]:
        results["auc_delta"] = float(
            results["engines"]["fp16"]["auc"] - results["engines"]["fp32"]["auc"]
        )
        results["latency_speedup"] = float(
            results["engines"]["fp32"]["latency"]["p50_ms"]
            / results["engines"]["fp16"]["latency"]["p50_ms"]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the synthetic risk MLP with TensorRT FP16.")
    parser.add_argument("--config", default="configs/tensorrt.json", type=Path)
    parser.add_argument("--out", default="results/tensorrt_results.json", type=Path)
    args = parser.parse_args()
    result = run(args.config, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
