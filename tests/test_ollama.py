import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tokenwatt.ollama import OllamaClient, OllamaError


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            self._send(200, {"version": "0.0.1"})
        elif self.path == "/api/tags":
            self._send(200, {"models": [{"name": "qwen3:8b", "size": 5}]})
        elif self.path == "/api/ps":
            self._send(200, {"models": []})
        else:
            self._send(404, {"error": "nope"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, req))
        if req.get("model") == "missing:1b":
            self._send(404, {"error": "model 'missing:1b' not found"})
        elif self.path == "/api/generate":
            self._send(200, {"eval_count": 3, "done": True})
        elif self.path == "/api/show":
            self._send(200, {"details": {"family": "qwen3"}})
        else:
            self._send(404, {"error": "nope"})


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.requests = []
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()


def _url(srv):
    return f"http://127.0.0.1:{srv.server_address[1]}"


def test_basic_calls(server):
    c = OllamaClient(_url(server))
    assert c.version() == "0.0.1"
    assert c.tags()[0]["name"] == "qwen3:8b"
    assert c.ps() == []
    assert c.show("qwen3:8b")["details"]["family"] == "qwen3"
    assert c.generate("qwen3:8b", "hi", {"num_predict": 3})["eval_count"] == 3
    path, req = server.requests[-1]
    assert req["stream"] is False and req["options"]["num_predict"] == 3


def test_unload_sends_keep_alive_zero(server):
    OllamaClient(_url(server)).unload("qwen3:8b")
    assert server.requests[-1][1]["keep_alive"] == 0


def test_missing_model_message(server):
    with pytest.raises(OllamaError) as e:
        OllamaClient(_url(server)).generate("missing:1b", "hi", {})
    assert "ollama pull missing:1b" in str(e.value)


def test_not_running():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(OllamaError) as e:
        OllamaClient(f"http://127.0.0.1:{port}", timeout=2).version()
    assert "not running" in str(e.value)


def test_host_env_without_scheme(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11500")
    assert OllamaClient().base_url == "http://127.0.0.1:11500"
