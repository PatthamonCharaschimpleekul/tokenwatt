"""Shared fakes for bench/sweep tests (no GPU, no Ollama)."""

import threading
import time

from tokenwatt.ollama import OllamaError

QWEN3_INFO = {
    "general.architecture": "qwen3",
    "qwen3.block_count": 36,
    "qwen3.attention.head_count": 32,
    "qwen3.attention.head_count_kv": 8,
    "qwen3.attention.key_length": 128,
    "qwen3.attention.value_length": 128,
    "qwen3.embedding_length": 4096,
}


class FakeClient:
    """eval_count 128 in 1.28 s -> 100 tok/s per stream.

    parallel=False makes concurrent requests serialise (aggregate stays flat).
    """

    def __init__(self, loaded=(), tags=None, vram_fraction=1.0, parallel=True, base_url="fake",
                 model_info=None):
        self.model_info = model_info or QWEN3_INFO
        self.loaded = list(loaded)
        self._tags = tags if tags is not None else [{"name": "qwen3:8b", "size": 5_000_000_000,
                               "details": {"family": "qwen3", "quantization_level": "Q4_K_M",
                                           "parameter_size": "8.2B"}}]
        self.vram_fraction = vram_fraction
        self.parallel = parallel
        self.base_url = base_url
        self.unloaded = []
        self.generated = []
        self.pulled = []
        self._lock = threading.Lock()

    def tags(self):
        return self._tags

    def ps(self):
        return [{"name": m, "size": 6_000_000_000,
                 "size_vram": int(6_000_000_000 * self.vram_fraction)} for m in self.loaded]

    def show(self, model):
        if not any(t["name"] == model for t in self._tags):
            raise OllamaError(f"model '{model}' is not pulled; run `ollama pull {model}`")
        return {"model_info": self.model_info, "details": {"family": "qwen3"}}

    def generate(self, model, prompt, options, keep_alive=None):
        self.show(model)
        if self.parallel:
            return self._gen(model, options)
        with self._lock:  # serialised server: one at a time
            return self._gen(model, options)

    def _gen(self, model, options):
        if model not in self.loaded:
            self.loaded.append(model)
        self.generated.append((model, dict(options)))
        # real wall time so serialised vs parallel is visible; serial delay must dwarf CI overhead
        time.sleep(0.03 if self.parallel else 0.1)
        n = options.get("num_predict", 128)
        return {"eval_count": n, "eval_duration": int(n / 100 * 1e9),
                "prompt_eval_count": 20, "prompt_eval_duration": int(0.02 * 1e9)}

    def unload(self, model):
        self.unloaded.append(model)
        if model in self.loaded:
            self.loaded.remove(model)

    def pull(self, model):  # must never be called by tokenwatt
        self.pulled.append(model)


class FakeMeter:
    """Reports a fixed 64 J over 1.3 s for every measured block."""

    capped = 0.0

    def __init__(self, *a, joules=64.0, **k):
        self.joules = joules
        self.result = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.result = {"joules": self.joules, "seconds": 1.3, "avg_w": self.joules / 1.3,
                       "peak_w": 60.0, "samples": 20, "method": "counter",
                       "avg_sm_clock_mhz": 2000.0, "avg_mem_util_pct": 80.0,
                       "sampled_seconds": 1.3, "avg_mem_clock_mhz": 14001.0,
                       "power_capped_frac": self.capped}
        return False


class CappedMeter(FakeMeter):
    capped = 1.0


class NoneMeter(FakeMeter):
    def __exit__(self, *exc):
        self.result = {"joules": None, "seconds": 1.3, "avg_w": None, "peak_w": None,
                       "samples": 0, "method": "none", "avg_sm_clock_mhz": None,
                       "avg_mem_util_pct": None, "sampled_seconds": 0.0,
                       "avg_mem_clock_mhz": None, "power_capped_frac": None}
        return False


FAKE_GPU = {"available": True, "name": "Fake GPU", "peak_gbps": 672.0}
NO_GPU = {"available": False, "reason": "no gpu"}


QWEN3MOE_INFO = {
    "general.architecture": "qwen3moe",
    "general.parameter_count": 30532122624,
    "qwen3moe.block_count": 48,
    "qwen3moe.attention.head_count": 32,
    "qwen3moe.attention.head_count_kv": 4,
    "qwen3moe.embedding_length": 2048,
    "qwen3moe.expert_count": 128,
    "qwen3moe.expert_used_count": 8,
    "qwen3moe.expert_feed_forward_length": 768,
}
