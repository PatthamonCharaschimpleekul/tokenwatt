"""tokenwatt command line."""

from __future__ import annotations

import argparse
import json
import sys

from . import bench, export, history, power, recommend, report, sweep
from .gpu import gpu_info
from .ollama import OllamaClient, OllamaError


def _print_result(r: dict, as_json: bool, power_limit):
    if as_json:
        print(json.dumps(r, indent=2, default=str))
        return
    rows = r.get("rows") if "rows" in r else [r]
    print(report.format_table(rows))
    for n in r.get("notes", []):
        print(f"\nnote: {n}")
    if r.get("skipped"):
        print(f"\nskipped: {', '.join(r['skipped'])}")
    tips = recommend.recommend(r, power_limit)
    if tips:
        print("\nRecommendations:")
        for t in tips:
            print(f"- {t}")


def _watts(s: str) -> list[float]:
    try:
        return [float(x) for x in s.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected watts like 55,90,140, got {s!r}") from None


def main(argv=None) -> int:
    # Windows consoles default to cp1252, which can't print "CO₂"
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    p = argparse.ArgumentParser(prog="tokenwatt", description=(
        "Local LLM decode vs your GPU's memory-bandwidth roofline, with joules per token."))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="GPU facts and peak bandwidth")
    sub.add_parser("models", help="pulled Ollama models")
    b = sub.add_parser("bench", help="benchmark one model")
    b.add_argument("model")
    b.add_argument("--num-predict", type=int, default=128)
    b.add_argument("--runs", type=int, default=3)
    b.add_argument("--num-ctx", type=int)
    b.add_argument("--concurrency", type=int, default=1)
    s = sub.add_parser("sweep", help="try context sizes, sibling quants and parallel streams")
    s.add_argument("model")
    s.add_argument("--budget", type=int, default=900, help="seconds (default 900)")
    s.add_argument("--temp-server", action="store_true",
                   help="start a temporary parallel Ollama server if yours queues requests")
    s.add_argument("--unload-main", action="store_true",
                   help="allow unloading models loaded in your main Ollama first")
    ps = sub.add_parser("power-sweep", help="speed and J/token across GPU power limits")
    ps.add_argument("model")
    ps.add_argument("--apply", action="store_true",
                    help="set each limit with nvidia-smi -pl (admin/root); original is restored")
    ps.add_argument("--limits", default=list(power.DEFAULT_LIMITS), type=_watts,
                    help="watts, comma-separated (used with --apply)")
    ps.add_argument("--label", help="tag for this run, e.g. the laptop power mode")
    ps.add_argument("--concurrency", default="1,4")
    ps.add_argument("--num-ctx", type=int, default=4096)
    ps.add_argument("--temp-server", action="store_true")
    ps.add_argument("--unload-main", action="store_true")
    ex = sub.add_parser("export", help="write anonymised results JSON to share")
    ex.add_argument("file")
    h = sub.add_parser("history", help="recent saved results")
    h.add_argument("--limit", type=int, default=10)
    for sp in (b, s, ps, h):
        sp.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    try:
        if a.cmd == "info":
            print(json.dumps(gpu_info(), indent=2))
        elif a.cmd == "models":
            c = OllamaClient()
            loaded = {m.get("name") for m in c.ps()}
            for t in c.tags():
                q = (t.get("details") or {}).get("quantization_level") or ""
                print(f"{t['name']:<40} {t.get('size', 0) / 1e9:6.2f} GB  {q:<8}"
                      f"{' (loaded)' if t['name'] in loaded else ''}")
        elif a.cmd == "bench":
            opts = {"num_ctx": a.num_ctx} if a.num_ctx else {}
            r = bench.run_bench(a.model, num_predict=a.num_predict, runs=a.runs, options=opts,
                                concurrency=a.concurrency)
            history.append(r)
            _print_result(r, a.json, gpu_info().get("power_limit_w"))
        elif a.cmd == "sweep":
            def prog(done, total, msg):
                print(f"[{done}/{total}] {msg}", file=sys.stderr, flush=True)
            r = sweep.run_sweep(a.model, budget_s=a.budget, temp_server=a.temp_server,
                                unload_main=a.unload_main, progress=prog)
            history.append({"kind": "sweep", **r})
            _print_result(r, a.json, gpu_info().get("power_limit_w"))
        elif a.cmd == "power-sweep":
            def prog(done, total, msg):
                print(f"[{done}/{total}] {msg}", file=sys.stderr, flush=True)
            r = power.run_power_sweep(
                a.model, apply=a.apply, limits=a.limits,
                label=a.label, concurrency=tuple(int(x) for x in a.concurrency.split(",")),
                num_ctx=a.num_ctx, temp_server=a.temp_server, unload_main=a.unload_main,
                progress=prog)
            history.append(r)
            _print_result(r, a.json, None)
        elif a.cmd == "export":
            n = export.write(history.read(0), a.file)
            print(f"wrote {n} rows to {a.file} (anonymised; share it by hand if you like)")
        elif a.cmd == "history":
            rows = []
            for r in history.read(a.limit):
                rows += r["rows"] if r.get("rows") is not None else [r]
            print(json.dumps(rows, indent=2, default=str) if a.json else
                  (report.format_table(rows) if rows else "no history yet"))
    except (OllamaError, power.PowerLimitError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
