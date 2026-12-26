#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found: install CUDA Toolkit first" >&2
  exit 1
fi

make -C cuda cuda
python -m prodbench.cuda.benchmark \
  --device cuda --config configs/cuda.json --out results/cuda_results.json

python -m prodbench.tensorrt.export --config configs/tensorrt.json --out artifacts
python -m prodbench.tensorrt.benchmark \
  --config configs/tensorrt.json --out results/tensorrt_results.json
