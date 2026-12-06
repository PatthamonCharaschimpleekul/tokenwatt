"""Plain-language advice from a bench or sweep result. Advice only: nothing is applied."""

from __future__ import annotations


def _pct(a, b):
    return (1 - a / b) * 100 if a is not None and b else None


def recommend(result: dict, power_limit_w: float | None = None,
              power_limit_range_w: list | None = None) -> list[str]:
    rows = result.get("rows")
    base = rows[0] if rows else result
    if not base:
        return ["No measurements yet: run bench or a sweep first."]
    tips = []
    roof = base.get("roofline") or {}
    verdict = roof.get("verdict")
    power_limit_w = power_limit_w or base.get("power_limit_w")
    power_limit_range_w = power_limit_range_w or base.get("power_limit_range_w")

    if verdict == "cpu_offload":
        ctx = base.get("context_length")
        tips.append(
            f"Only {base.get('vram_fraction', 0):.0%} of the model sits in VRAM"
            + (f" at a {ctx}-token context" if ctx else "")
            + ". Most of that is KV cache for a long context. Lower num_ctx (e.g. 4096 or 8192) "
              "so it fits: per request `\"options\": {\"num_ctx\": 8192}`, in chat "
              "`/set parameter num_ctx 8192`, a Modelfile `PARAMETER num_ctx 8192`, or server-wide "
              "OLLAMA_CONTEXT_LENGTH=8192. A smaller quantization also helps.")
    if (roof.get("kv_share") or 0) > 0.2:
        tips.append(
            f"KV cache is {roof['kv_share']:.0%} of the bytes read per token. Server settings "
            "OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 roughly halve it "
            "(set them on your server yourself; tokenwatt does not change server settings).")
    if verdict in ("memory_bound_near_peak", "memory_bound"):
        tips.append(
            "Decode is limited by memory bandwidth, not compute: the GPU spends most of each token "
            "waiting for weights. Faster decode comes from moving fewer bytes (smaller quant, "
            "smaller KV) or serving several streams at once so each weight read makes several "
            "tokens.")
        tips.append(
            "Because compute is mostly idle during decode, a lower GPU power limit usually costs "
            "little speed but saves energy. If you want to try it, it is your choice and needs "
            "admin rights, e.g. `nvidia-smi -pl <watts>`; tokenwatt does not change it. Rerun "
            "bench afterwards to see the J/token change.")
    capped = verdict == "power_capped" or (base.get("power_capped_frac") or 0) >= 0.5
    if capped:
        sm = base.get("avg_sm_clock_mhz")
        rng = (f" This GPU accepts {power_limit_range_w[0]:.0f}-{power_limit_range_w[1]:.0f} W."
               if power_limit_range_w else "")
        mem, mem_max = base.get("avg_mem_clock_mhz"), base.get("max_mem_clock_mhz")
        if mem and mem_max and mem < 0.95 * mem_max:
            mem_txt = (f", and the memory clock also dropped (average {mem:.0f} MHz of "
                       f"{mem_max:.0f} MHz max), so both compute and bandwidth were throttled")
        elif mem and mem_max:
            mem_txt = ", while memory kept running at full speed"
        else:
            mem_txt = ""
        tips.append(
            f"The GPU ran at its power limit ({power_limit_w or '?'} W) and the driver cut compute "
            f"clocks{f' to about {sm:.0f} MHz' if sm else ''}{mem_txt}. The power limit, not the "
            "memory's rated bandwidth, sets the speed." + rng +
            " On a laptop, the vendor's performance/turbo mode or Windows 'Best performance' power "
            "mode usually raises it. Your choice; tokenwatt does not change it.")
        tips.append(
            "Under a power cap, fewer bytes per token still helps: a smaller quantization or KV "
            "cache moves less data, which leaves more of the power budget for compute.")
    if verdict == "underutilized":
        tips.append(
            "Effective bandwidth is far below the GPU's peak. Check for other GPU work, thermal or "
            "power throttling, or a very small model where per-token overheads dominate.")
    avg_w = base.get("avg_w")
    if not capped and power_limit_w and avg_w and avg_w >= 0.9 * power_limit_w:
        tips.append(
            f"The GPU averaged {avg_w:.0f} W against a {power_limit_w:.0f} W limit, so it is "
            "power-capped (common on laptops): clocks drop to stay under the cap.")

    if rows:
        if result.get("parallel_detected") is False and not any("temp server" in r["label"]
                                                                 for r in rows):
            tips.append("Your server queued parallel requests. OLLAMA_NUM_PARALLEL=4 on your server "
                        "lets several streams share each weight read.")
        best = next((r for r in rows if r["label"] == result.get("best_label")), None)
        if best and best is not base and base.get("joules_per_token"):
            saved = _pct(best["joules_per_token"], base["joules_per_token"])
            speed = (best.get("aggregate_tps") or 0) / (base.get("aggregate_tps") or 1)
            tips.append(f"Most efficient setting: {best['label']}: {saved:.0f}% less energy per "
                        f"token than baseline, {speed:.1f}x the total tokens/s.")
        for s in result.get("suggestions") or []:
            tips.append(f"Compare quantization: {s['tag']}: {s['note']}")
    return tips
