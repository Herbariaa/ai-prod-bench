#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

pytest
python -m prodbench.rag.generate --out data
python -m prodbench.rag.evaluate --config configs/rag.json --out results/rag_results.json
python scripts/plot_rag.py
make -C cuda cpu
python -m prodbench.cuda.benchmark --device cpu --config configs/cuda.json --out results/cuda_cpu_full.json
python -m prodbench.tensorrt.export --config configs/tensorrt.json --out artifacts
