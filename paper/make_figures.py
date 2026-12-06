"""Build the paper's figures and tables from tokenwatt export JSON files in paper/data/.

Usage: uv run --group paper python paper/make_figures.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "build"


def load_rows() -> list[dict]:
    rows = []
    for f in sorted(DATA.glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8"))["rows"]:
            r["_source"] = f.stem
            # v0.2.0 exports predate this field; 14001 MHz is NVML's max for the RTX 5070 Ti Laptop
            r.setdefault("max_mem_clock_mhz", 14001)
            rows.append(r)
    return rows


def short(model: str) -> str:
    return model.replace(":latest", "")


def tex_escape(s: str) -> str:
    return re.sub(r"([_&%#])", r"\\\1", s)


def stream_rows(rows):
    """Concurrency rows from power sweeps, keyed by (model, limit)."""
    out = {}
    for r in rows:
        if r.get("power_mode_label") is None and r.get("target_limit_w") is None:
            continue
        key = (short(r["model"]), round(r.get("target_limit_w") or r.get("power_limit_w") or 0))
        out.setdefault(key, []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["concurrency"])
    return out


def fig_streams(rows):
    groups = stream_rows(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for (model, limit), rs in sorted(groups.items()):
        c = [r["concurrency"] for r in rs]
        a1.plot(c, [r["aggregate_tps"] for r in rs], marker="o", label=f"{model} ({limit} W)")
        a2.plot(c, [r["joules_per_token"] for r in rs], marker="o")
    for a, y in ((a1, "total tokens/s"), (a2, "J / token")):
        a.set_xlabel("concurrent streams")
        a.set_ylabel(y)
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8])
        a.set_xticklabels(["1", "2", "4", "8"])
        a.grid(alpha=0.3)
    a1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "streams.pdf")
    plt.close(fig)


def fig_power(rows):
    """Speed and J/token vs enforced power limit (only when several limits were measured)."""
    single = [r for r in rows if r.get("concurrency") == 1 and r.get("target_limit_w")]
    models = sorted({short(r["model"]) for r in single})
    if not single:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for m in models:
        rs = sorted((r for r in single if short(r["model"]) == m),
                    key=lambda r: r["target_limit_w"])
        x = [r["target_limit_w"] for r in rs]
        a1.plot(x, [r["decode_tps"] for r in rs], marker="o", label=m)
        a2.plot(x, [r["joules_per_token"] for r in rs], marker="o")
    a1.set_ylabel("decode tokens/s")
    a2.set_ylabel("J / token")
    for a in (a1, a2):
        a.set_xlabel("GPU power limit (W)")
        a.grid(alpha=0.3)
    a1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "power.pdf")
    plt.close(fig)
    return True


def _mem_pct(x):
    roof = x.get("roofline") or {}
    pct, mem, mx = roof.get("pct_of_peak"), x.get("avg_mem_clock_mhz"), x.get("max_mem_clock_mhz")
    return pct / (mem / mx) if pct and mem and mx else None


def _f(v, fmt):
    return "--" if v is None else format(v, fmt)


def table_main(rows):
    lines = []
    for (model, limit), rs in sorted(stream_rows(rows).items()):
        for x in rs:
            roof = x.get("roofline") or {}
            lines.append(
                f"{tex_escape(model)} & {x['concurrency']} & {x['decode_tps']:.1f} & "
                f"{x['aggregate_tps']:.1f} & {_f(roof.get('pct_of_peak'), '.0f')} & "
                f"{_f(_mem_pct(x), '.0f')} & {x['avg_w']:.1f} & "
                f"{_f(x.get('avg_sm_clock_mhz'), '.0f')} & "
                f"{_f((x.get('avg_mem_clock_mhz') or 0) / 1000, '.1f')} & "
                f"{(x.get('vram_fraction') or 0) * 100:.0f} & {x['joules_per_token']:.3f} \\\\")
    (OUT / "table_streams.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_single(rows):
    lines = []
    for x in rows:
        if x.get("power_mode_label") is not None or x.get("target_limit_w") is not None:
            continue
        roof = x.get("roofline") or {}
        lines.append(
            f"{tex_escape(short(x['model']))} & {x.get('context_length') or ''} & "
            f"{(x.get('vram_fraction') or 0) * 100:.0f} & {x['decode_tps']:.1f} & "
            f"{_f(roof.get('pct_of_peak'), '.0f')} & {x['avg_w']:.1f} & "
            f"{x['joules_per_token']:.3f} \\\\")
    (OUT / "table_single.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    if not rows:
        print("no data in paper/data/*.json", file=sys.stderr)
        return 1
    fig_streams(rows)
    has_power = fig_power(rows)
    table_main(rows)
    table_single(rows)
    print(f"{len(rows)} rows; power figure: {has_power}; output in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
