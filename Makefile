.PHONY: test rag cuda-cpu export-trt chart gpu

test:
	pytest

rag:
	python -m prodbench.rag.evaluate --config configs/rag.json --out results/rag_results.json

cuda-cpu:
	$(MAKE) -C cuda cpu
	python -m prodbench.cuda.benchmark --device cpu --config configs/cuda.json --out results/cuda_cpu_full.json

export-trt:
	python -m prodbench.tensorrt.export --config configs/tensorrt.json --out artifacts

chart:
	python scripts/plot_rag.py

gpu:
	bash scripts/run_gpu.sh
