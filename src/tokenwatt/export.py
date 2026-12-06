"""Anonymised export of results for sharing (whitelist of fields; never uploads)."""

from __future__ import annotations

import json
import platform
from pathlib import Path

from . import __version__

ROW_KEYS = {
    "label", "gpu", "driver", "os", "model", "quantization", "concurrency", "decode_tps",
    "prefill_tps", "aggregate_tps", "generated_tokens", "prompt_tokens", "weight_bytes",
    "vram_fraction", "context_length", "joules_per_token", "joules_per_token_above_idle",
    "avg_w", "idle_w", "energy_method", "avg_sm_clock_mhz", "avg_mem_clock_mhz",
    "max_mem_clock_mhz", "max_sm_clock_mhz",
    "power_capped_frac", "power_limit_w", "power_limit_range_w", "target_limit_w",
    "power_mode_label", "grid_g_per_kwh", "co2_g_per_mtok",
}
OPTION_KEYS = {"num_ctx", "num_predict", "num_batch", "num_gpu", "temperature", "seed"}
ROOFLINE_KEYS = {"bytes_per_token", "kv_bytes_per_token", "kv_share", "effective_gbps",
                 "peak_gbps", "pct_of_peak", "pct_of_peak_at_mem_clock", "verdict"}


def _flatten(records):
    for r in records:
        if r.get("rows") is not None:
            yield from r["rows"]
        elif r.get("model"):
            yield r


def _row(r: dict) -> dict:
    out = {k: r[k] for k in ROW_KEYS if k in r}
    out["options"] = {k: v for k, v in (r.get("options") or {}).items() if k in OPTION_KEYS}
    out["roofline"] = {k: v for k, v in (r.get("roofline") or {}).items() if k in ROOFLINE_KEYS}
    out["date"] = str(r.get("timestamp", ""))[:10]
    out.setdefault("os", platform.system())
    return out


def anonymize(records: list[dict]) -> dict:
    return {"tokenwatt_version": __version__, "rows": [_row(r) for r in _flatten(records)]}


def write(records: list[dict], path) -> int:
    data = anonymize(records)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return len(data["rows"])
