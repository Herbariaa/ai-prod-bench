from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prodbench.serving.benchmark import run_benchmark, stream_chat


class _MockHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # /v1/models
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "mock-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if payload.get("model") == "broken-model":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"server error")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = ["你好", "，这是", "一个", "测试"]
        for chunk in chunks:
            time.sleep(0.002)
            event = {"choices": [{"delta": {"content": chunk}}]}
            self.wfile.write(("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()
        usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}
        self.wfile.write(("data: " + json.dumps(usage) + "\n\n").encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def mock_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_stream_chat_measures_ttft_tpot_and_usage(mock_server):
    result = stream_chat(mock_server, "mock-model", "hi", max_tokens=4, timeout=10)
    assert result["ok"] is True
    assert result["output_tokens"] == 4
    assert result["approximate_tokens"] is False
    assert result["ttft_s"] is not None and result["ttft_s"] > 0
    assert result["tpot_s"] is not None and result["tpot_s"] >= 0
    assert result["latency_s"] >= result["ttft_s"]


def test_run_benchmark_multiple_concurrency_levels(mock_server, tmp_path):
    config = {
        "model": "mock-model",
        "prompt": "hi",
        "max_tokens": 4,
        "warmup": 0,
        "concurrency": [1, 2],
        "requests_per_level": 2,
        "timeout_s": 10,
    }
    out = tmp_path / "serving.json"
    report = run_benchmark(config, base_url=mock_server, out_path=out)
    assert report["server_models"] == ["mock-model"]
    for level in (1, 2):
        result = report["results"][f"concurrency_{level}"]
        assert result["ok"] == 2
        assert result["errors"] == 0
        assert result["ttft_ms"]["p50"] is not None
        assert result["tpot_ms"]["p50"] is not None
        assert result["output_tokens_total"] == 8
        assert result["output_tokens_per_s"] > 0
    assert json.loads(out.read_text(encoding="utf-8"))["config"]["model"] == "mock-model"


def test_run_benchmark_records_errors_when_server_fails(mock_server):
    config = {
        "model": "broken-model",
        "prompt": "hi",
        "max_tokens": 4,
        "warmup": 0,
        "concurrency": [1],
        "requests_per_level": 2,
        "timeout_s": 10,
    }
    report = run_benchmark(config, base_url=mock_server)
    result = report["results"]["concurrency_1"]
    assert result["ok"] == 0
    assert result["errors"] == 2
    assert result["error_samples"]
    assert result["ttft_ms"]["p50"] is None


def test_unreachable_server_is_reported_not_raised():
    result = stream_chat("http://127.0.0.1:1", "mock-model", "hi", max_tokens=4, timeout=2)
    assert result["ok"] is False
    assert result["error"]
