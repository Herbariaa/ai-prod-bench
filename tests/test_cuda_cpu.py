import ctypes
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _reference(loadings: np.ndarray, factors: np.ndarray) -> np.ndarray:
    n_factors, n_assets = loadings.shape
    n_days = factors.shape[0]
    out = np.empty((3, n_assets), dtype=np.float32)
    for i in range(n_assets):
        w = loadings[:, i]
        value = 1.0
        peak = 1.0
        max_dd = 0.0
        sum_r = 0.0
        sum_r2 = 0.0
        for t in range(n_days):
            r = float(np.dot(w, factors[t]))
            value *= 1.0 + r
            peak = max(peak, value)
            max_dd = max(max_dd, (peak - value) / peak)
            sum_r += r
            sum_r2 += r * r
        mean = sum_r / n_days
        var = max(sum_r2 / n_days - mean * mean, 0.0)
        out[0, i] = value
        out[1, i] = max_dd
        out[2, i] = np.sqrt(var) * np.sqrt(252.0)
    return out


def test_cpu_reference_matches_numpy(tmp_path):
    subprocess.run(["make", "-C", str(ROOT / "cuda"), "cpu"], check=True)
    lib = ctypes.CDLL(str(ROOT / "cuda" / "libbacktest_cpu.so"))
    lib.backtest_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.backtest_cpu.restype = ctypes.c_int
    rng = np.random.default_rng(7)
    loadings = np.ascontiguousarray(rng.normal(0, 0.1, (3, 17)), dtype=np.float32)
    factors = np.ascontiguousarray(rng.normal(0, 0.01, (40, 3)), dtype=np.float32)
    out = np.empty((3, 17), dtype=np.float32)
    rc = lib.backtest_cpu(
        loadings.ctypes.data, factors.ctypes.data, out.ctypes.data, 17, 40, 3
    )
    assert rc == 0
    expected = _reference(loadings, factors)
    assert np.allclose(out, expected, rtol=1e-5, atol=1e-6)
