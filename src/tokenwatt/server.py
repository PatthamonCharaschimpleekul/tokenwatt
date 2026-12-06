"""tokenwatt MCP server (stdio)."""

from __future__ import annotations

import anyio
from mcp.server.mcpserver import MCPServer

from . import bench as _bench
from . import export as _export
from . import power as _power
from . import history as _history
from . import recommend as _recommend
from . import report, sweep
from .gpu import gpu_info as _gpu_info
from .ollama import OllamaClient, OllamaError

mcp = MCPServer(
    "tokenwatt",
    instructions=(
        "Measures local Ollama LLM decode against the GPU memory-bandwidth roofline, with "
        "real energy (J/token) and CO2. Never pulls models or changes system/GPU settings; "
        "ask the user before suggesting they pull a model."
    ),
)
jobs = sweep.JobManager()


def _err(e: Exception) -> dict:
    return {"error": str(e)}


def _strip(r: dict) -> dict:
    """Drop bulky per-run rows from tool output; they stay in history."""
    return {k: v for k, v in r.items() if k != "runs"}


@mcp.tool()
def gpu_info() -> dict:
    """GPU name, VRAM, peak memory bandwidth (GB/s), power limit and energy-counter support."""
    return _gpu_info()


@mcp.tool()
def list_models() -> dict:
    """Locally pulled Ollama models (size, quantization) and which are loaded now."""
    try:
        c = OllamaClient()
        return {
            "models": [{"name": t["name"], "size_gb": round(t.get("size", 0) / 1e9, 2),
                        "quantization": (t.get("details") or {}).get("quantization_level"),
                        "family": (t.get("details") or {}).get("family")} for t in c.tags()],
            "loaded": [m.get("name") for m in c.ps()],
        }
    except OllamaError as e:
        return _err(e)


@mcp.tool()
async def bench(model: str, num_predict: int = 128, runs: int = 3, num_ctx: int | None = None,
                concurrency: int = 1) -> dict:
    """Benchmark one model: decode tok/s, effective GB/s vs peak, verdict, J/token, CO2.

    Takes ~0.5-2 minutes. num_ctx sets the context window for this run only.
    """
    opts = {"num_ctx": num_ctx} if num_ctx else {}
    try:
        r = await anyio.to_thread.run_sync(
            lambda: _bench.run_bench(model, num_predict=num_predict, runs=runs, options=opts,
                                     concurrency=concurrency))
    except OllamaError as e:
        return _err(e)
    _history.append(r)
    out = _strip(r)
    out["table"] = report.format_table([r])
    out["recommendations"] = _recommend.recommend(r, _gpu_info().get("power_limit_w"))
    return out


@mcp.tool()
def sweep_start(model: str, budget_s: int = 900, temp_server: bool = False,
                unload_main: bool = False) -> dict:
    """Start a background sweep (context sizes, sibling quants, 1/2/4 streams). Returns job_id.

    temp_server=True: if the user's Ollama queues parallel requests, start a separate temporary
    `ollama serve` (OLLAMA_NUM_PARALLEL set) for the stream rows; it is always stopped after.
    Only pass it when the user agreed. unload_main=True: allow unloading models the user has
    loaded in their main server first (ask the user before passing it).
    """
    if jobs.busy():
        return {"error": "a sweep is already running on this GPU; wait for it or job_cancel it "
                         "(two at once would spoil each other's measurements)"}

    def job(cancel, progress):
        r = sweep.run_sweep(model, budget_s=budget_s, temp_server=temp_server,
                            unload_main=unload_main, cancel=cancel, progress=progress)
        _history.append({"kind": "sweep", **r})
        return r

    return {"job_id": jobs.start(job), "hint": "poll job_status; sweeps take 5-15 minutes"}


@mcp.tool()
def power_sweep_start(model: str, label: str | None = None, concurrency: list[int] | None = None,
                      temp_server: bool = False, unload_main: bool = False) -> dict:
    """Measure speed and J/token at the CURRENT GPU power limit (background job), tagged with
    the limit and an optional label such as the laptop power mode. Never changes the limit:
    to sweep limits, the user runs `tokenwatt power-sweep MODEL --apply` in an admin shell."""
    if jobs.busy():
        return {"error": "a sweep is already running on this GPU; wait for it or job_cancel it"}

    def job(cancel, progress):
        r = _power.run_power_sweep(model, apply=False, label=label,
                                   concurrency=tuple(concurrency or (1, 4)),
                                   temp_server=temp_server, unload_main=unload_main,
                                   cancel=cancel, progress=progress)
        _history.append(r)
        return r

    return {"job_id": jobs.start(job), "hint": "poll job_status; job_result gives the table"}


@mcp.tool()
def export(path: str) -> dict:
    """Write all saved results as anonymised JSON (whitelisted fields, no hostnames or paths)
    to `path`, for the user to share by hand. Nothing is uploaded."""
    try:
        n = _export.write(_history.read(0), path)
    except OSError as e:
        return _err(e)
    return {"written": path, "rows": n}


@mcp.tool()
def job_status(job_id: str) -> dict:
    """Progress of a sweep job: state (running/done/error/cancelled), done/total, message."""
    try:
        return jobs.status(job_id)
    except KeyError:
        return {"error": f"unknown job {job_id}"}


@mcp.tool()
def job_result(job_id: str) -> dict:
    """Result table, notes and recommendations of a finished sweep job."""
    try:
        st = jobs.status(job_id)
    except KeyError:
        return {"error": f"unknown job {job_id}"}
    r = jobs.result(job_id)
    if st["state"] != "done" or r is None:
        return st
    return {
        "table": report.format_table(r["rows"]),
        "best": r.get("best_label"),
        "parallel_detected": r.get("parallel_detected"),
        "skipped": r.get("skipped", []),
        "notes": r["notes"],
        "recommendations": _recommend.recommend(r, _gpu_info().get("power_limit_w")),
        "rows": [_strip(x) for x in r["rows"]],
    }


@mcp.tool()
def job_cancel(job_id: str) -> dict:
    """Cancel a sweep; it stops after the current measurement and cleans up."""
    try:
        return jobs.cancel(job_id)
    except KeyError:
        return {"error": f"unknown job {job_id}"}


@mcp.tool()
def recommend(model: str) -> dict:
    """Advice from the latest saved bench/sweep of this model (nothing is applied)."""
    recs = [r for r in _history.read(0) if r.get("model") == model]
    if not recs:
        return {"error": f"no saved results for {model}; run bench first"}
    return {"recommendations": _recommend.recommend(recs[-1], _gpu_info().get("power_limit_w"))}


@mcp.tool()
def history(limit: int = 10) -> dict:
    """Recent saved results (summary rows) for before/after comparisons."""
    rows = []
    for r in _history.read(limit):
        if r.get("rows") is not None:
            rows += r.get("rows", [])
        else:
            rows.append(r)
    return {"table": report.format_table(rows) if rows else "no history yet"}


def main():
    mcp.run("stdio")


if __name__ == "__main__":
    main()
