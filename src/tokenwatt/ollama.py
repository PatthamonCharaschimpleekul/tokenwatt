"""Tiny Ollama HTTP client (stdlib only, never goes through a system proxy)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    pass


def _default_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    if "://" not in host:
        host = "http://" + host
    # 0.0.0.0 is a bind address, not something to connect to
    return host.replace("://0.0.0.0", "://127.0.0.1").rstrip("/")


class OllamaClient:
    def __init__(self, base_url: str | None = None, timeout: float = 600):
        self.base_url = (base_url or _default_url()).rstrip("/")
        self.timeout = timeout
        # local Ollama must bypass any system/env proxy
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _req(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", "")
            except Exception:
                msg = ""
            model = (body or {}).get("model")
            if e.code == 404 and model:
                raise OllamaError(f"model '{model}' is not pulled; run `ollama pull {model}` "
                                  f"yourself if you want it ({msg})") from None
            raise OllamaError(f"Ollama {method} {path} failed: HTTP {e.code} {msg}") from None
        except TimeoutError:
            raise OllamaError(f"Ollama at {self.base_url} did not answer within "
                              f"{self.timeout:.0f} s") from None
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            raise OllamaError(f"Ollama is not running at {self.base_url} ({e})") from None

    def version(self) -> str:
        return self._req("GET", "/api/version").get("version", "")

    def tags(self) -> list[dict]:
        return self._req("GET", "/api/tags").get("models", [])

    def ps(self) -> list[dict]:
        return self._req("GET", "/api/ps").get("models", [])

    def show(self, model: str) -> dict:
        return self._req("POST", "/api/show", {"model": model})

    def generate(self, model: str, prompt: str, options: dict, keep_alive=None) -> dict:
        body = {"model": model, "prompt": prompt, "stream": False, "options": options}
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        return self._req("POST", "/api/generate", body)

    def unload(self, model: str) -> None:
        self._req("POST", "/api/generate", {"model": model, "keep_alive": 0})
