# CUDA asset-backtest benchmark

This is a synthetic proxy for the production workload described in the case study:
**100,000 assets, one batch, 15min → 2min on an RTX 4090 24GB**. It is not the
company code or company data.

## Workload

- `n_assets = 100,000`, `n_days = 2,520`, `n_factors = 4`.
- `loadings[K, N]` and `factors[T, K]` produce each asset's daily return.
- One fused kernel computes final value, maximum drawdown and annualized
  volatility in one pass.
- `loadings` is laid out `[K, N]`; threads in a warp read adjacent assets. The
  factor vector is broadcast across the warp.
- Host memory is pinned and copied asynchronously on a CUDA stream.

## Build and run on an NVIDIA GPU

```bash
make -C cuda cuda
python -m prodbench.cuda.benchmark \
  --device cuda --config configs/cuda.json --out results/cuda_results.json
```

`ARCH=sm_89` is the default (RTX 4090). Override it for another GPU, for
example `make -C cuda cuda ARCH=sm_86`.

The output JSON contains CPU median, CUDA median, end-to-end speedup and
`max_abs_diff` between the two implementations. The checked-in
`results/cuda_cpu_full.json` has `"cuda": null`; the repository does not invent
a GPU result.

## What this benchmark does not reproduce

The production workload had a much larger host-to-device transfer volume and a
different CPU baseline. This synthetic harness isolates the fused-kernel and
coalesced-access path; it does not claim that pinned-memory/async-copy alone
produces the production 7.5× speedup. The production 15min→2min and 18GB→9GB
figures remain company reference results.
