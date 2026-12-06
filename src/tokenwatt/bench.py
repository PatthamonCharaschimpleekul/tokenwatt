"""One benchmark: decode speed + energy + roofline for one model/options/concurrency."""

from __future__ import annotations

import platform
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import roofline
from .gpu import PowerMeter, gpu_info, measure_idle
from .ollama import OllamaClient, OllamaError

DEFAULT_PROMPT = (
    "Write a long, detailed story about a lighthouse keeper who discovers that the "
    "light is sending messages to ships from the future. Describe every scene in depth."
)


class Cancelled(Exception):
    pass


def find_tag(client, model: str) -> dict:
    names = {model, model if ":" in model else model + ":latest"}
    for t in client.tags():
        if t.get("name") in names or t.get("model") in names:
            return t
    raise OllamaError(f"model '{model}' is not pulled; run `ollama pull {model}` yourself "
                      "if you want it")


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def run_bench(model: str, *, client=None, prompt: str = DEFAULT_PROMPT, num_predict: int = 128,
              runs: int = 3, options: dict | None = None, concurrency: int = 1,
              meter_factory=PowerMeter, info_fn=gpu_info, idle_fn=measure_idle,
              cancel: threading.Event | None = None, cleanup: bool = True) -> dict:
    client = client or OllamaClient()
    concurrency = max(1, int(concurrency))
    runs = max(1, int(runs))
    loaded_before = [m.get("name") for m in client.ps()]
    tag = find_tag(client, model)
    weight_bytes = int(tag.get("size") or 0)
    model_info = client.show(model).get("model_info") or {}
    kv_tok = roofline.kv_bytes_per_token(model_info)
    active_frac = roofline.active_weight_fraction(model_info)
    info = info_fn()
    idle_w = idle_fn(2.0) if info.get("available") else None
    opts = {"temperature": 0, "seed": 42, "num_predict": int(num_predict), **(options or {})}

    def one():
        return client.generate(model, prompt, opts)

    run_rows = []
    vram_fraction = context_length = None
    try:
        def check():
            if cancel is not None and cancel.is_set():
                raise Cancelled()

        check()
        client.generate(model, prompt, {**opts, "num_predict": 8})  # warm-up: load + caches
        entry = next((m for m in client.ps() if m.get("name") == tag.get("name", model)), None)
        vram_fraction = (entry["size_vram"] / entry["size"]
                         if entry and entry.get("size") else None)
        context_length = entry.get("context_length") if entry else None
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for _ in range(runs):
                check()
                with meter_factory() as m:
                    t0 = time.perf_counter()
                    resps = list(pool.map(lambda _: one(), range(concurrency)))
                    wall = time.perf_counter() - t0
                gen = sum(r.get("eval_count", 0) for r in resps)
                per_stream = [r["eval_count"] / (r["eval_duration"] / 1e9)
                              for r in resps if r.get("eval_duration")]
                prefill = [r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9)
                           for r in resps if r.get("prompt_eval_duration")]
                e = m.result
                run_rows.append({
                    "generated_tokens": gen,
                    "prompt_tokens": resps[0].get("prompt_eval_count", 0),
                    "wall_s": wall,
                    "decode_tps": _median(per_stream),
                    "prefill_tps": _median(prefill),
                    "aggregate_tps": gen / wall if wall > 0 else None,
                    "joules": e["joules"],
                    "meter_seconds": e["seconds"],
                    "avg_w": e["avg_w"],
                    "peak_w": e["peak_w"],
                    "energy_method": e["method"],
                    "avg_sm_clock_mhz": e["avg_sm_clock_mhz"],
                    "avg_mem_util_pct": e["avg_mem_util_pct"],
                    "avg_mem_clock_mhz": e.get("avg_mem_clock_mhz"),
                    "power_capped_frac": e.get("power_capped_frac"),
                })
    finally:
        unloaded = []
        if cleanup and model not in loaded_before and tag.get("name") not in loaded_before:
            try:
                client.unload(model)
                unloaded.append(model)
            except OllamaError:
                pass

    decode_tps = _median([r["decode_tps"] for r in run_rows])
    aggregate = _median([r["aggregate_tps"] for r in run_rows])
    gen = statistics.median([r["generated_tokens"] for r in run_rows])
    joules = _median([r["joules"] for r in run_rows])
    seconds = _median([r["meter_seconds"] for r in run_rows])
    jpt = joules / gen if joules is not None and gen else None
    jpt_idle = ((joules - idle_w * seconds) / gen
                if jpt is not None and idle_w is not None else None)
    grid = roofline.grid_factor()
    prompt_tokens = run_rows[0]["prompt_tokens"] if run_rows else 0
    ctx = prompt_tokens + num_predict / 2  # mean context length during decode
    # concurrent streams share weight reads but each has its own KV cache
    steps_per_s = (aggregate / concurrency) if concurrency > 1 and aggregate else decode_tps
    capped = _median([r["power_capped_frac"] for r in run_rows])
    avg_mem = _median([r["avg_mem_clock_mhz"] for r in run_rows])
    max_mem = info.get("max_mem_clock_mhz")
    mem_ratio = avg_mem / max_mem if avg_mem and max_mem else None
    if not info.get("available"):
        vram_fraction = None  # no NVIDIA GPU: "offload" advice would be wrong
    roof = roofline.analyze(weight_bytes, kv_tok * concurrency if kv_tok else None, ctx,
                            steps_per_s or 0.0, info.get("peak_gbps"), vram_fraction,
                            power_capped=bool(capped is not None and capped >= 0.5),
                            active_fraction=active_frac, mem_clock_ratio=mem_ratio)
    return {
        "model": model,
        "quantization": (tag.get("details") or {}).get("quantization_level"),
        "options": opts,
        "concurrency": concurrency,
        "server": getattr(client, "base_url", None),
        "gpu": info.get("name"),
        "driver": info.get("driver"),
        "os": platform.system(),
        "runs": run_rows,
        "decode_tps": decode_tps,
        "prefill_tps": _median([r["prefill_tps"] for r in run_rows]),
        "aggregate_tps": aggregate,
        "generated_tokens": gen,
        "prompt_tokens": prompt_tokens,
        "weight_bytes": weight_bytes,
        "vram_fraction": vram_fraction,
        "context_length": context_length,
        "joules_per_token": jpt,
        "joules_per_token_above_idle": jpt_idle,
        "avg_w": _median([r["avg_w"] for r in run_rows]),
        "avg_sm_clock_mhz": _median([r["avg_sm_clock_mhz"] for r in run_rows]),
        "avg_mem_clock_mhz": avg_mem,
        "max_mem_clock_mhz": max_mem,
        "max_sm_clock_mhz": info.get("max_sm_clock_mhz"),
        "power_capped_frac": capped,
        "power_limit_w": info.get("power_limit_w"),
        "power_limit_range_w": info.get("power_limit_range_w"),
        "idle_w": idle_w,
        "energy_method": run_rows[0]["energy_method"] if run_rows else "none",
        "grid_g_per_kwh": grid,
        "co2_g_per_mtok": roofline.co2_grams(jpt * 1e6, grid) if jpt is not None else None,
        "roofline": roof,
        "loaded_before": loaded_before,
        "unloaded": unloaded,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
