# RTX 3070 GPU runbook（给协作者 / DSH 的操作说明）

对应 Issue：[#4 Run CUDA + TensorRT benchmarks on RTX 3070 (sm_86) and submit results JSON](https://github.com/Herbariaa/ai-prod-bench/issues/4)

目标：在一台 RTX 3070（8GB，Ampere，`sm_86`）的机器上运行仓库里的 CUDA 与 TensorRT 基准，提交真实运行得到的 `results/cuda_results.json` 和 `results/tensorrt_results.json`。

> **只提交真实结果。** 如果某一步失败或 TensorRT 环境装不起来，记录报错、提交已完成部分，并开 Issue 说明；不要把模拟数字写进结果 JSON。RTX 3070 的数字与 4090 的生产参考值不同是正常的——仓库本来就是合成 benchmark，不是生产复现。

## 资源估算（3070 8GB 足够）

- CUDA：`loadings` 为 4×100,000 float32 ≈ 1.6MB，`factors` 为 2,520×4 ≈ 40KB，输出 3×100,000 ≈ 1.2MB；不需要存整张 `T×N` 矩阵。
- TensorRT：64→128→64→1 的 MLP，workspace 2GB；8GB 显存足够。运行前关闭占用显存的程序即可。

## 环境准备

推荐 **WSL2 Ubuntu 22.04**（如果机器是 Windows）或原生 Linux。

```bash
# 1) 确认 GPU 驱动和 CUDA 工具链
nvidia-smi                     # 应显示 NVIDIA GeForce RTX 3070
nvcc --version                 # 需要 CUDA Toolkit（提供 nvcc）
g++ --version
make --version

# 2) 克隆并切分支（不要直接推 master）
git clone https://github.com/Herbariaa/ai-prod-bench.git
cd ai-prod-bench
git checkout -b bench/rtx3070-gpu-results

# 3) Python 环境（3.10–3.12）
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -r requirements-gpu.txt
```

`requirements-gpu.txt` 包含 `torch>=2.2` 与 `tensorrt>=10.0`。TensorRT 的 pip 安装依赖 CUDA 版本；如果 `pip install -r requirements-gpu.txt` 失败，请记录 Python / CUDA / pip 版本与报错，尝试安装与 CUDA 匹配的 `tensorrt-cu12` 或使用 NVIDIA 官方 TensorRT 包，再继续。

## 运行 CUDA 基准

**关键：RTX 3070 是 `sm_86`，不是默认的 `sm_89`（4090）。** 必须在构建前覆盖 `ARCH`：

```bash
export ARCH=sm_86
make -C cuda clean
make -C cuda cuda ARCH=sm_86

python -m prodbench.cuda.benchmark \
  --device cuda --config configs/cuda.json --out results/cuda_results.json
```

检查输出：

- `results/cuda_results.json` 中 `cuda` 不为 `null`，`cuda.device` 包含 `RTX 3070`；
- `cuda.median_ms` / `min_ms` / `max_ms`、`speedup_e2e` 为正数；
- `max_abs_diff` 为有限小数，与 CPU 结果对拍通过（float32 下通常很小）；
- `meta.platform` / `python` / `numpy` 等字段已记录。

如果遇到 `no kernel image is available for execution on the device`，说明架构没对上：确认 `ARCH=sm_86` 并重新 `make -C cuda clean && make -C cuda cuda ARCH=sm_86`。

## 运行 TensorRT 基准

```bash
python -m prodbench.tensorrt.export \
  --config configs/tensorrt.json --out artifacts

python -m prodbench.tensorrt.benchmark \
  --config configs/tensorrt.json --out results/tensorrt_results.json
```

检查输出：

- `engines.fp32` 与 `engines.fp16` 都存在；
- 每个引擎包含 `auc` 与 `latency.p50_ms` / `p95_ms` / `qps`；
- `auc_delta`、`latency_speedup` 为有限值；
- `meta.gpu` 显示 RTX 3070，`meta.torch` / `meta.tensorrt` 记录版本。

如果 TensorRT 构建失败（例如 workspace OOM、CUDA/TensorRT 版本不匹配），请保留完整报错并提交 Issue 评论；**可以只提交 CUDA 结果，不要编造 TensorRT 数字**。

## 提交 PR

```bash
pytest -q
git add results/cuda_results.json results/tensorrt_results.json
git commit -m "bench: add RTX 3070 CUDA and TensorRT results"
git push -u origin bench/rtx3070-gpu-results
```

在 GitHub 上对 `master` 开 PR，正文附上：

```text
Closes #4

环境：RTX 3070 8GB / 驱动版本 / CUDA x.y / TensorRT x.y / PyTorch x.y / Python x.y
命令：...
CUDA：cpu median=... ms, cuda median=... ms, speedup=..., max_abs_diff=...
TensorRT：fp32 p50=... ms, fp16 p50=... ms, latency_speedup=..., auc_delta=...
备注：...
```

只提交 `results/*.json`（和必要的文档修正）；不要提交 `artifacts/`、`.venv/`、编译产物或模型权重（`.gitignore` 已覆盖大部分）。

## 给 DSH 的任务说明（可复制）

下面这段可以直接发给 DSH，让它自动完成操作：

```text
请帮我完成 ai-prod-bench 的 RTX 3070 GPU 基准任务。

仓库：https://github.com/Herbariaa/ai-prod-bench
先阅读 docs/RTX3070_RUNBOOK.md 和 Issue #4（以及 #1 的背景）。我的机器是 RTX 3070 8GB（sm_86）。

要求：
1. 克隆仓库并创建分支 bench/rtx3070-gpu-results，不要直接修改 master。
2. 检查 nvidia-smi、nvcc --version、g++、make、python 版本，记录到最终报告。
3. 按 runbook 创建虚拟环境，安装 `.[dev]` 与 requirements-gpu.txt。
4. CUDA 必须用 `ARCH=sm_86` 构建：`make -C cuda clean && make -C cuda cuda ARCH=sm_86`，然后运行 `python -m prodbench.cuda.benchmark --device cuda --config configs/cuda.json --out results/cuda_results.json`。
5. 运行 TensorRT export 与 benchmark，输出到 results/tensorrt_results.json。
6. 运行 pytest -q，确认已有测试通过。
7. 检查两个结果 JSON：不能有 null 的 GPU 指标，设备名应为 RTX 3070；把关键数字和版本写进 PR 描述。
8. 提交 results/cuda_results.json 与 results/tensorrt_results.json（如 TensorRT 失败，只提交成功的部分并在 PR/Issue 中贴出完整错误，绝不填模拟数字），推送分支并创建到 master 的 PR，引用 Issue #4。
9. 不要提交 artifacts/、.venv/、.so 或模型权重。

如果任何步骤失败，请停下并报告：执行的命令、完整错误输出、当前环境，以及你认为原因。不要猜测或伪造数字。
```
