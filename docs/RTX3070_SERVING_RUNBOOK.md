# RTX 3070 vLLM serving benchmark runbook（给协作者 / DSH）

对应 Issue：[#6 Run vLLM serving benchmark (TTFT / TPOT / throughput) on RTX 3070](https://github.com/Herbariaa/ai-prod-bench/issues/6)

目标：在 RTX 3070 8GB（`sm_86`）上用 vLLM 启动一个小模型，运行 `prodbench.serving.benchmark`，提交真实测得的 `results/serving_results.json`。

> 只提交真实结果。vLLM 安装失败、OOM 或模型下载失败时，记录报错并开 Issue/PR 说明，不要填模拟数字。

## 环境

- WSL2 Ubuntu 22.04 / 24.04（Windows 上 vLLM 需要 WSL2；原生 Linux 也可以）
- NVIDIA 驱动可用：`nvidia-smi` 应显示 RTX 3070 8GB
- Python 3.10–3.12，建议新建虚拟环境
- 建议先关闭其他占用显存的程序

```bash
git clone https://github.com/Herbariaa/ai-prod-bench.git
cd ai-prod-bench
git checkout -b bench/rtx3070-vllm-serving
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install vllm
pip install -e .
```

vLLM 版本与 CUDA 需要匹配；如果 `pip install vllm` 失败，请记录 Python / 驱动 / CUDA / 报错，参考 vLLM 官方安装说明选择与 CUDA 12.x 匹配的 wheel，不要跳过记录。

## 启动 vLLM 服务（终端 A）

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --dtype float16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.85 \
  --port 8000
```

等待服务就绪（终端 B）：

```bash
curl http://127.0.0.1:8000/v1/models
```

如果 3070 8GB 显存不足，先把 `--gpu-memory-utilization` 降到 `0.8`、`--max-model-len` 降到 `512`，并确认没有其他进程占用显存。0.5B 模型在 8GB 上通常足够。

## 运行 benchmark（终端 B）

```bash
python -m prodbench.serving.benchmark \
  --config configs/serving.json \
  --out results/serving_results.json
```

`configs/serving.json` 默认：Qwen2.5-0.5B-Instruct、concurrency `[1, 4, 8]`、每档 8 个请求、max_tokens=64、2 次 warmup。也可以临时覆盖：

```bash
python -m prodbench.serving.benchmark \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --config configs/serving.json --out results/serving_results.json
```

检查结果文件：

- `results.concurrency_1` / `concurrency_4` / `concurrency_8` 的 `ok` 应等于 `requests`，`errors` 为 0；
- `ttft_ms.p50/p95`、`tpot_ms.p50/p95`、`latency_ms` 为有限正数；
- `output_tokens_per_s`、`requests_per_s` 为正数；
- `approximate_token_counts` 应为 `false`（vLLM 应返回 usage）；如果为 `true`，在 PR 里说明；
- `server_models` 应包含 Qwen 模型名。

## 运行测试并提交 PR

```bash
pytest -q
git add results/serving_results.json
git commit -m "bench: add RTX 3070 vLLM serving results"
git push -u origin bench/rtx3070-vllm-serving
```

在 GitHub 上向 `master` 开 PR，正文附：

```text
Closes #6

环境：RTX 3070 8GB / 驱动版本 / vLLM 版本 / PyTorch 版本 / CUDA 版本 / Python 版本
模型：Qwen/Qwen2.5-0.5B-Instruct
命令：vllm serve ...；python -m prodbench.serving.benchmark ...
concurrency=1：TTFT p50/p95=..., TPOT p50/p95=..., output tokens/s=...
concurrency=4：...
concurrency=8：...
备注：...
```

只提交 `results/serving_results.json`（如需要可附文档修正），不要提交 `.venv/`、模型权重、缓存或日志。

## 给 DSH 的任务说明（可复制）

```text
请帮我完成 ai-prod-bench 的 RTX 3070 vLLM serving benchmark 任务。

仓库：https://github.com/Herbariaa/ai-prod-bench
先阅读 docs/RTX3070_SERVING_RUNBOOK.md 与 Issue #6。我的机器是 RTX 3070 8GB（sm_86，WSL2 Ubuntu）。

要求：
1. 克隆仓库并创建分支 bench/rtx3070-vllm-serving，不要直接修改 master。
2. 检查 nvidia-smi、Python 版本，创建虚拟环境并安装 vllm 与 `pip install -e .`。
3. 按 runbook 用 vllm serve 启动 Qwen/Qwen2.5-0.5B-Instruct（float16，max-model-len 1024，gpu-memory-utilization 0.85，port 8000）。
4. 等 /v1/models 可用后运行 `python -m prodbench.serving.benchmark --config configs/serving.json --out results/serving_results.json`。
5. 运行 pytest -q，确认测试通过。
6. 检查结果 JSON 的 concurrency_1/4/8 均无错误，记录关键数字与版本。
7. 只提交 results/serving_results.json，推送分支并创建到 master 的 PR，引用 Issue #6。
8. 如果 vLLM 安装失败、OOM 或下载失败，停下并贴完整错误与环境信息，不要伪造结果。
```
