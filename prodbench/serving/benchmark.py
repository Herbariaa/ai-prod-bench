"""OpenAI-compatible serving benchmark for vLLM (TTFT / TPOT / throughput).

This module uses only the Python standard library so it can be copied to a GPU
machine without installing extra client packages.  It targets any server that
implements ``POST /v1/chat/completions`` with SSE streaming (vLLM does).

Measured client-side, per request:
- TTFT: request start → first streamed content chunk
- TPOT: (request end − first token) / (completion_tokens − 1)
- latency: request start → end
Aggregated per concurrency level: P50/P95, output tokens/s, requests/s.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = "请用三句话解释什么是检索增强生成（RAG），并说明重排的作用。"


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "mean": None}
    return {
        "p50": statistics.median(values),
        "p95": _percentile(values, 95),
        "mean": statistics.fmean(values),
    }


def stream_chat(
    base_url: str,
    model: str,
    prompt: str = DEFAULT_PROMPT,
    *,
    max_tokens: int = 64,
    timeout: float = 120.0,
    temperature: float = 0.0,
    api_key: str = "EMPTY",
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one streaming chat request and return timing/token measurements."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    start = time.perf_counter()
    first_token_time: float | None = None
    content_parts: list[str] = []
    usage: dict[str, Any] | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    content_parts.append(str(content))
        end = time.perf_counter()
    except Exception as exc:  # network / HTTP / timeout
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "ttft_s": None,
            "tpot_s": None,
            "latency_s": time.perf_counter() - start,
            "output_tokens": 0,
            "approximate_tokens": False,
        }

    if usage and usage.get("completion_tokens") is not None:
        output_tokens = int(usage["completion_tokens"])
        approximate = False
    else:
        # Fallback when the server does not return usage: count SSE chunks.
        output_tokens = len(content_parts)
        approximate = True
    ttft = (first_token_time - start) if first_token_time is not None else None
    tpot = None
    if first_token_time is not None and output_tokens > 1:
        tpot = max(0.0, (end - first_token_time) / (output_tokens - 1))
    return {
        "ok": True,
        "error": None,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "latency_s": end - start,
        "output_tokens": output_tokens,
        "approximate_tokens": approximate,
        "content_chars": sum(len(part) for part in content_parts),
    }


def _probe_models(base_url: str, timeout: float = 10.0) -> list[str]:
    url = base_url.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return [str(item.get("id")) for item in payload.get("data", []) if item.get("id")]
    except Exception:
        return []


def run_benchmark(
    config: dict[str, Any],
    *,
    base_url: str | None = None,
    model: str | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run concurrency levels sequentially and return a JSON-serialisable report."""
    base_url = (base_url or os.getenv("VLLM_BASE_URL") or config.get("base_url") or "http://127.0.0.1:8000").rstrip("/")
    model = model or os.getenv("VLLM_MODEL") or str(config.get("model") or "")
    if not model:
        raise ValueError("serving config 需要 model（或设置 VLLM_MODEL）")
    prompt = str(config.get("prompt") or DEFAULT_PROMPT)
    max_tokens = int(config.get("max_tokens", 64))
    timeout = float(config.get("timeout_s", 120.0))
    warmup = int(config.get("warmup", 2))
    levels = [int(level) for level in (config.get("concurrency") or [1, 4, 8])]
    requests_per_level = int(config.get("requests_per_level", 8))
    extra_body = config.get("extra_body") or None

    def one() -> dict[str, Any]:
        return stream_chat(
            base_url,
            model,
            prompt,
            max_tokens=max_tokens,
            timeout=timeout,
            extra_body=extra_body,
        )

    report: dict[str, Any] = {
        "meta": {
            "benchmark": "ai-prod-bench/serving",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": "Synthetic serving benchmark; production serving numbers are separate.",
        },
        "config": {
            "base_url": base_url,
            "model": model,
            "prompt_chars": len(prompt),
            "max_tokens": max_tokens,
            "timeout_s": timeout,
            "warmup": warmup,
            "concurrency": levels,
            "requests_per_level": requests_per_level,
        },
        "server_models": _probe_models(base_url, timeout=min(10.0, timeout)),
        "results": {},
    }

    for level in levels:
        for _ in range(warmup):
            one()
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as pool:
            futures = [pool.submit(one) for _ in range(requests_per_level)]
            rows = [future.result() for future in futures]
        wall = time.perf_counter() - started
        ok_rows = [row for row in rows if row.get("ok")]
        errors = [row.get("error") for row in rows if not row.get("ok")]
        ttfts = [row["ttft_s"] for row in ok_rows if row.get("ttft_s") is not None]
        tpots = [row["tpot_s"] for row in ok_rows if row.get("tpot_s") is not None]
        latencies = [row["latency_s"] for row in ok_rows if row.get("latency_s") is not None]
        total_tokens = sum(int(row.get("output_tokens", 0)) for row in ok_rows)
        report["results"][f"concurrency_{level}"] = {
            "concurrency": level,
            "requests": len(rows),
            "ok": len(ok_rows),
            "errors": len(errors),
            "error_samples": [str(e)[:200] for e in errors[:3]],
            "ttft_ms": {k: (v * 1000.0 if v is not None else None) for k, v in _summary(ttfts).items()},
            "tpot_ms": {k: (v * 1000.0 if v is not None else None) for k, v in _summary(tpots).items()},
            "latency_ms": {k: (v * 1000.0 if v is not None else None) for k, v in _summary(latencies).items()},
            "output_tokens_total": total_tokens,
            "wall_time_s": wall,
            "output_tokens_per_s": (total_tokens / wall) if wall > 0 else None,
            "requests_per_s": (len(ok_rows) / wall) if wall > 0 else None,
            "approximate_token_counts": any(row.get("approximate_tokens") for row in ok_rows),
        }

    if out_path:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible (vLLM) serving endpoint")
    parser.add_argument("--config", default="configs/serving.json")
    parser.add_argument("--out", default="results/serving_results.json")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = run_benchmark(
        config,
        base_url=args.base_url or None,
        model=args.model or None,
        out_path=args.out,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    total_ok = sum(int(item["ok"]) for item in report["results"].values())
    return 0 if total_ok > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
