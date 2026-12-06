"""Decode roofline: bytes read per token vs the GPU's peak memory bandwidth."""

from __future__ import annotations

import os

DEFAULT_GRID_G_PER_KWH = 475.0  # rough world average; override with TOKENWATT_GRID_G_PER_KWH


def kv_bytes_per_token(model_info: dict, kv_dtype_bytes: float = 2.0) -> int | None:
    """KV-cache bytes stored (and re-read every decode step) per context token."""
    arch = model_info.get("general.architecture")
    if not arch:
        return None
    g = lambda k: model_info.get(f"{arch}.{k}")  # noqa: E731
    layers, kv_heads = g("block_count"), g("attention.head_count_kv")
    heads, emb = g("attention.head_count"), g("embedding_length")
    head_dim = emb // heads if emb and heads else None
    k_len = g("attention.key_length") or head_dim
    v_len = g("attention.value_length") or head_dim
    if not (layers and kv_heads and k_len and v_len):
        return None
    # some archs report per-layer lists (e.g. hybrid models); use the mean
    if isinstance(kv_heads, list):
        kv_heads = sum(kv_heads) / len(kv_heads)
    return int(layers * kv_heads * (k_len + v_len) * kv_dtype_bytes)


def decode_bytes_per_token(weight_bytes: int, kv_per_token: int | None, ctx_tokens: float) -> int:
    return int(weight_bytes + (kv_per_token or 0) * ctx_tokens)


def analyze(weight_bytes, kv_per_token, ctx_tokens, decode_tps, peak_gbps, vram_fraction,
            power_capped: bool = False) -> dict:
    notes = [
        "Weight bytes = model file size; it slightly overstates bytes read "
        "(only one row of the token-embedding table is read per token)."
    ]
    if kv_per_token is None:
        notes.append("KV-cache size unknown for this architecture: counted weights only.")
    bpt = decode_bytes_per_token(weight_bytes, kv_per_token, ctx_tokens)
    eff = bpt * decode_tps / 1e9
    pct = eff / peak_gbps * 100 if peak_gbps else None
    if vram_fraction is not None and vram_fraction < 0.99:
        verdict = "cpu_offload"
        notes.append(f"Only {vram_fraction:.0%} of the model is in VRAM; the rest runs from "
                     "system RAM, which is several times slower. That is the main bottleneck.")
    elif power_capped:
        verdict = "power_capped"
        notes.append("The GPU hit its power limit and the driver lowered compute clocks, so "
                     "compute (not memory bandwidth) set the pace for this run.")
    elif pct is None:
        verdict = "unknown_peak"
    elif pct >= 60:
        verdict = "memory_bound_near_peak"
    elif pct >= 30:
        verdict = "memory_bound"
    else:
        verdict = "underutilized"
    return {
        "bytes_per_token": bpt,
        "kv_bytes_per_token": kv_per_token,
        "kv_share": (kv_per_token or 0) * ctx_tokens / bpt if bpt else 0.0,
        "effective_gbps": eff,
        "peak_gbps": peak_gbps,
        "pct_of_peak": pct,
        "verdict": verdict,
        "notes": notes,
    }


def grid_factor() -> float:
    return float(os.environ.get("TOKENWATT_GRID_G_PER_KWH", DEFAULT_GRID_G_PER_KWH))


def co2_grams(joules: float, g_per_kwh: float) -> float:
    return joules / 3.6e6 * g_per_kwh
