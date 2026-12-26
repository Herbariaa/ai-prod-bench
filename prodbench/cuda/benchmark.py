from __future__ import annotations

import argparse
import ctypes
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    if hasattr(lib, "backtest_cpu"):
        lib.backtest_cpu.argtypes = argtypes
        lib.backtest_cpu.restype = ctypes.c_int
    if hasattr(lib, "backtest_cuda"):
        lib.backtest_cuda.argtypes = list(argtypes)
        lib.backtest_cuda.restype = ctypes.c_int
        lib.backtest_cuda_device_name.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.backtest_cuda_device_name.restype = ctypes.c_int
    return lib


def _timed(fn: Any, repeats: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def run(
    config_path: Path,
    lib_dir: Path,
    out_path: Path,
    device: str,
    quick: bool,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    n_assets = int(config["n_assets"])
    n_days = int(config["n_days"])
    n_factors = int(config["n_factors"])
    repeats = int(config.get("repeats", 5))
    warmup = int(config.get("warmup", 2))
    seed = int(config.get("seed", 20261227))
    if quick:
        n_assets, n_days, repeats, warmup = 2000, 252, 1, 0

    rng = np.random.default_rng(seed)
    loadings = np.ascontiguousarray(rng.normal(0.0, 0.15, (n_factors, n_assets)), dtype=np.float32)
    factors = np.ascontiguousarray(rng.normal(0.0002, 0.01, (n_days, n_factors)), dtype=np.float32)
    out = np.empty((3, n_assets), dtype=np.float32)

    cpu_lib = _load_library(lib_dir / "libbacktest_cpu.so")
    cpu_out = np.empty_like(out)

    def call_cpu() -> None:
        rc = cpu_lib.backtest_cpu(
            loadings.ctypes.data,
            factors.ctypes.data,
            cpu_out.ctypes.data,
            n_assets,
            n_days,
            n_factors,
        )
        if rc != 0:
            raise RuntimeError(f"backtest_cpu failed with code {rc}")

    cpu_times = _timed(call_cpu, repeats, warmup)
    result: dict[str, Any] = {
        "meta": {
            "benchmark": "ai-prod-bench/cuda",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "note": "Synthetic workload; production 15min->2min is a separate company result.",
        },
        "config": {
            "n_assets": n_assets,
            "n_days": n_days,
            "n_factors": n_factors,
            "repeats": repeats,
            "warmup": warmup,
            "seed": seed,
        },
        "cpu": {
            "median_ms": float(np.median(cpu_times)),
            "min_ms": float(np.min(cpu_times)),
            "max_ms": float(np.max(cpu_times)),
        },
        "cuda": None,
        "speedup_e2e": None,
        "max_abs_diff": None,
        "status": "ok",
    }

    if device == "cuda":
        cuda_lib = _load_library(lib_dir / "libbacktest_cuda.so")
        cuda_out = np.empty_like(out)

        def call_cuda() -> None:
            rc = cuda_lib.backtest_cuda(
                loadings.ctypes.data,
                factors.ctypes.data,
                cuda_out.ctypes.data,
                n_assets,
                n_days,
                n_factors,
            )
            if rc != 0:
                raise RuntimeError(f"backtest_cuda failed with code {rc}")

        cuda_times = _timed(call_cuda, repeats, warmup)
        name_buf = ctypes.create_string_buffer(256)
        cuda_lib.backtest_cuda_device_name(name_buf, len(name_buf))
        result["cuda"] = {
            "device": name_buf.value.decode("utf-8", errors="replace"),
            "median_ms": float(np.median(cuda_times)),
            "min_ms": float(np.min(cuda_times)),
            "max_ms": float(np.max(cuda_times)),
        }
        result["speedup_e2e"] = float(result["cpu"]["median_ms"] / result["cuda"]["median_ms"])
        result["max_abs_diff"] = float(np.max(np.abs(cpu_out - cuda_out)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the synthetic CUDA asset backtest.")
    parser.add_argument("--config", default="configs/cuda.json", type=Path)
    parser.add_argument("--lib-dir", default="cuda", type=Path)
    parser.add_argument("--out", default="results/cuda_results.json", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.config, args.lib_dir, args.out, args.device, args.quick)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
