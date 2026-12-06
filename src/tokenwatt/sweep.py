"""Sweep compute-for-bytes knobs, as a cancellable background job."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import uuid

from .bench import Cancelled, find_tag, run_bench
from .ollama import OllamaClient, OllamaError

CONC_CTX = 4096  # context per stream for concurrency rows (keeps KV small)

# approx bits per weight, for "what would this quant cost in bytes"
BITS = {"Q4_0": 4.5, "Q4_K_M": 4.85, "Q5_K_M": 5.7, "Q6_K": 6.6, "Q8_0": 8.5, "F16": 16.0,
        "BF16": 16.0}


def _base(name: str) -> str:
    return name.split(":")[0]


def suggest_quants(model: str, current_quant: str | None) -> list[dict]:
    """Tags worth comparing (never pulled by tokenwatt)."""
    if ":" not in model or model.endswith((":latest", ":cloud")) or "-" in model.split(":")[1]:
        return []
    cur = (current_quant or "Q4_K_M").upper()
    cur_bits = BITS.get(cur, 4.85)
    out = []
    for q in ("q4_K_M", "q8_0", "fp16"):
        key = "F16" if q == "fp16" else q.upper()
        if key == cur:
            continue
        ratio = BITS[key] / cur_bits
        out.append({
            "tag": f"{model}-{q}",
            "bytes_vs_current": round(ratio, 2),
            "note": f"~{ratio:.2f}x bytes per token, so decode about {1 / ratio:.2f}x the speed "
                    "if it fits in VRAM; higher bits = closer to original quality. "
                    f"Pull it yourself (`ollama pull {model}-{q}`) to include it.",
        })
    return out


def build_variants(model: str, client, *, ctx=(4096, 8192), concurrency=(1, 2, 4),
                   extra_models=()) -> list[dict]:
    tag = find_tag(client, model)
    family = (tag.get("details") or {}).get("family")
    vs = [{"label": "baseline", "model": model, "options": {}, "concurrency": 1}]
    vs += [{"label": f"num_ctx={c}", "model": model, "options": {"num_ctx": c}, "concurrency": 1}
           for c in ctx]
    for t in client.tags():
        n = t.get("name", "")
        d = t.get("details") or {}
        # same model, other quant: same name, family and parameter count (not qwen3:0.6b vs :8b)
        if n != tag.get("name") and _base(n) == _base(model) and d.get("family") == family \
                and d.get("parameter_size") == (tag.get("details") or {}).get("parameter_size"):
            vs.append({"label": n, "model": n, "options": {"num_ctx": CONC_CTX}, "concurrency": 1})
    vs += [{"label": m, "model": m, "options": {"num_ctx": CONC_CTX}, "concurrency": 1}
           for m in extra_models]
    vs += [{"label": f"streams={n}", "model": model, "options": {"num_ctx": CONC_CTX},
            "concurrency": n} for n in concurrency if n > 1]
    return vs


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TempServer:
    """A throwaway `ollama serve` on a free port with OLLAMA_NUM_PARALLEL set.

    Never touches the user's main server. Always stopped on exit.
    """

    def __init__(self, num_parallel: int = 4, port: int | None = None, popen=subprocess.Popen,
                 client_factory=OllamaClient, start_timeout: float = 30.0):
        self.num_parallel = num_parallel
        self.port = port or _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._popen = popen
        self._client_factory = client_factory
        self.start_timeout = start_timeout
        self.proc = None
        self.client = None
        self.stopped = False

    def __enter__(self):
        env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{self.port}",
                   OLLAMA_NUM_PARALLEL=str(self.num_parallel))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self.proc = self._popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=flags)
        self.client = self._client_factory(self.url)
        deadline = time.monotonic() + self.start_timeout
        try:
            while True:
                try:
                    self.client.version()
                    break
                except OllamaError:
                    if time.monotonic() > deadline or self.proc.poll() is not None:
                        raise OllamaError("temporary ollama server did not start") from None
                    time.sleep(0.3)
        except BaseException:
            self._stop()
            raise
        return self

    def _stop(self):
        if self.stopped or self.proc is None:
            self.stopped = True
            return
        try:  # free VRAM held by runner children before killing the server
            quick = self._client_factory(self.url)
            quick.timeout = 10  # a wedged server must not hang shutdown
            for m in quick.ps():
                quick.unload(m.get("name"))
        except Exception:
            pass
        try:
            if sys.platform == "win32" and isinstance(self.proc, subprocess.Popen):
                # kill the whole tree so llama runner children don't keep VRAM
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        finally:
            self.stopped = True

    def __exit__(self, *exc):
        self._stop()
        return False


def run_sweep(model: str, *, client=None, budget_s: float = 900, temp_server: bool = False,
              unload_main: bool = False, cancel: threading.Event | None = None, progress=None,
              bench_fn=run_bench, temp_server_factory=TempServer, ctx=(4096, 8192),
              concurrency=(1, 2, 4), runs: int = 2, num_predict: int = 128) -> dict:
    client = client or OllamaClient()
    t0 = time.monotonic()
    tag = find_tag(client, model)
    variants = build_variants(model, client, ctx=ctx, concurrency=concurrency)
    single = [v for v in variants if v["concurrency"] == 1]
    multi = [v for v in variants if v["concurrency"] > 1]
    total = len(variants)
    loaded_before = [m.get("name") for m in client.ps()]
    rows, skipped, notes = [], [], []
    parallel_detected = None
    done = 0

    def tick(msg):
        nonlocal done
        done += 1
        if progress:
            progress(done, total, msg)

    def over_budget():
        return time.monotonic() - t0 >= budget_s

    def run(v, c, label):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if over_budget():
            skipped.append(label)
            tick(f"skipped {label} (time budget)")
            return None
        try:
            r = bench_fn(v["model"], client=c, options=v["options"], concurrency=v["concurrency"],
                         cleanup=False, cancel=cancel, runs=runs, num_predict=num_predict)
        except OllamaError as e:
            notes.append(f"{label}: {e}")
            tick(f"failed {label}")
            return None
        r["label"] = label
        rows.append(r)
        tick(f"done {label}")
        return r

    def unload_ours(c, keep):
        for m in c.ps():
            if m.get("name") not in keep:
                try:
                    c.unload(m.get("name"))
                except OllamaError:
                    pass

    try:
        for v in single:
            run(v, client, v["label"])
        base1 = next((r for r in rows if r["label"] == f"num_ctx={CONC_CTX}"), None)
        def skip_rest(note, msg):
            nonlocal total
            if note:
                notes.append(note)
            skipped.extend(v["label"] for v in multi[1:])
            total -= len(multi) - 1
            if progress:
                progress(done, total, msg)

        if multi:
            first = run(multi[0], client, multi[0]["label"])
            if first and base1 and base1.get("aggregate_tps"):
                parallel_detected = first["aggregate_tps"] >= 1.2 * base1["aggregate_tps"]
            if parallel_detected:
                for v in multi[1:]:
                    run(v, client, v["label"])
            elif parallel_detected is None:
                skip_rest(None if not first else
                          f"Could not tell whether your server runs requests in parallel "
                          f"(no num_ctx={CONC_CTX} row to compare), so stream rows were skipped.",
                          "skipped stream rows (no comparison row)")
            elif not temp_server:
                first["label"] += " (queued by server)"
                skip_rest("Your Ollama server runs requests one at a time, so extra streams add no "
                          "throughput. Rerun with temp_server=True (tokenwatt starts a separate "
                          "temporary server), or set OLLAMA_NUM_PARALLEL=4 on your server yourself.",
                          "skipped stream rows (server queues requests)")
            else:
                first["label"] += " (queued by server)"
                unload_ours(client, loaded_before)
                user_loaded = [m.get("name") for m in client.ps()]
                if user_loaded and not unload_main:
                    skip_rest(f"Models are loaded in your main Ollama ({', '.join(user_loaded)}) and "
                              "share the same VRAM, so the temp server was not started. Rerun with "
                              "unload_main=True to unload them first.",
                              "skipped stream rows (main server busy)")
                else:
                    for m in user_loaded:
                        client.unload(m)
                        notes.append(f"Unloaded {m} from your main server (unload_main=True).")
                    one = {"label": "streams=1", "model": model,
                           "options": {"num_ctx": CONC_CTX}, "concurrency": 1}
                    todo = [one] + multi
                    total = done + len(todo)  # rows still to run, on temp servers
                    try:
                        for i, v in enumerate(todo):
                            # one server per stream count: Ollama reserves KV for every slot
                            with temp_server_factory(num_parallel=v["concurrency"]) as ts:
                                if not any(t.get("name") == tag.get("name")
                                           for t in ts.client.tags()):
                                    skipped.extend(x["label"] for x in todo[i:])
                                    total -= len(todo) - i
                                    notes.append("The temporary server can't see your models (it "
                                                 "uses a different models folder, e.g. a system "
                                                 "service install). Set OLLAMA_MODELS to your "
                                                 "models folder and rerun.")
                                    if progress:
                                        progress(done, total, "skipped (temp server has no models)")
                                    break
                                run(v, ts.client, v["label"] + " (temp server)")
                                unload_ours(ts.client, [])
                    except (OllamaError, OSError) as e:  # keep the rows already measured
                        notes.append(f"The temporary Ollama server could not be used ({e}); "
                                     "remaining stream rows were skipped.")
                        if progress:
                            progress(done, done, "stopped (temp server)")
    finally:
        unload_ours(client, loaded_before)

    best = min((r for r in rows if r.get("joules_per_token") is not None),
               key=lambda r: r["joules_per_token"], default=None)
    return {
        "model": model,
        "rows": rows,
        "skipped": skipped,
        "parallel_detected": parallel_detected,
        # only suggest pulls when no sibling quant was available to compare
        "suggestions": [] if any(v["model"] != model for v in variants)
        else suggest_quants(model, (tag.get("details") or {}).get("quantization_level")),
        "notes": notes,
        "best_label": best["label"] if best else None,
        "elapsed_s": time.monotonic() - t0,
    }


class JobManager:
    """Runs fn(cancel=Event, progress=callable) in a thread; poll by id."""

    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def start(self, fn, **kw) -> str:
        jid = uuid.uuid4().hex[:8]
        job = {"state": "running", "done": 0, "total": 0, "message": "starting",
               "result": None, "cancel": threading.Event(), "t0": time.monotonic()}

        def progress(done, total, msg):
            job.update(done=done, total=total, message=msg)

        def target():
            try:
                job["result"] = fn(cancel=job["cancel"], progress=progress, **kw)
                job["state"] = "done"
                job["message"] = "finished"
            except Cancelled:
                job["state"] = "cancelled"
                job["message"] = "cancelled; cleaned up"
            except Exception as e:  # report, never crash the server
                job["state"] = "error"
                job["message"] = f"{type(e).__name__}: {e}"

        with self._lock:
            self._jobs[jid] = job
        threading.Thread(target=target, daemon=True).start()
        return jid

    def busy(self) -> bool:
        return any(j["state"] == "running" for j in self._jobs.values())

    def status(self, jid: str) -> dict:
        j = self._jobs[jid]
        return {"job_id": jid, "state": j["state"], "done": j["done"], "total": j["total"],
                "message": j["message"], "elapsed_s": round(time.monotonic() - j["t0"], 1)}

    def result(self, jid: str):
        return self._jobs[jid]["result"]

    def cancel(self, jid: str) -> dict:
        self._jobs[jid]["cancel"].set()
        return self.status(jid)
