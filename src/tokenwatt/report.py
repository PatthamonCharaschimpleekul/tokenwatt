"""Markdown tables for bench/sweep results."""

from __future__ import annotations


def _f(v, fmt):
    return "–" if v is None else format(v, fmt)


def format_table(results: list[dict]) -> str:
    rows = [
        "| variant | streams | decode tok/s | total tok/s | eff. GB/s | % of peak | avg W "
        "| J/token | g CO₂ / 1M tok | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        roof = r.get("roofline") or {}
        label = r.get("label") or r.get("model")
        rows.append(
            f"| {label} | {r.get('concurrency', 1)} | {_f(r.get('decode_tps'), '.1f')} "
            f"| {_f(r.get('aggregate_tps'), '.1f')} | {_f(roof.get('effective_gbps'), '.0f')} "
            f"| {_f(roof.get('pct_of_peak'), '.0f')} | {_f(r.get('avg_w'), '.1f')} "
            f"| {_f(r.get('joules_per_token'), '.3f')} | {_f(r.get('co2_g_per_mtok'), '.0f')} "
            f"| {roof.get('verdict', '–')} |"
        )
    if results:
        r = results[0]
        rows.append("")
        rows.append(
            f"GPU: {r.get('gpu') or 'unknown'}, peak {_f((r.get('roofline') or {}).get('peak_gbps'), '.0f')} GB/s. "
            f"Energy: {r.get('energy_method')}. Grid factor: {r.get('grid_g_per_kwh')} g CO₂/kWh "
            "(set TOKENWATT_GRID_G_PER_KWH for your grid)."
        )
    return "\n".join(rows)
