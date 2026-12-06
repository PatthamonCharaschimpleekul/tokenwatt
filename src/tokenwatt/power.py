"""GPU power limits: read always; change only on explicit --apply (needs admin), always restore."""

from __future__ import annotations

import contextlib
import subprocess
import time

from .bench import Cancelled, run_bench
from .gpu import _load_nvml, _try
from .ollama import OllamaClient, OllamaError
from .sweep import TempServer

DEFAULT_LIMITS = (30, 45, 55, 65, 90, 115, 140)


class PowerLimitError(RuntimeError):
    pass


def read_limits(index: int = 0) -> dict:
    nv = _load_nvml()
    if nv is None:
        raise PowerLimitError("NVML not available (no NVIDIA GPU or driver).")
    h = nv.nvmlDeviceGetHandleByIndex(index)
    rng = _try(lambda: nv.nvmlDeviceGetPowerManagementLimitConstraints(h)) or [None, None]
    cur = _try(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h))
    # nvidia-smi -pl writes the management limit; the enforced limit can be lower (other limiters)
    mgmt = _try(lambda: nv.nvmlDeviceGetPowerManagementLimit(h))
    dflt = _try(lambda: nv.nvmlDeviceGetPowerManagementDefaultLimit(h))
    mw = lambda v: v / 1000 if v else None  # noqa: E731
    return {"current_w": mw(cur), "management_w": mw(mgmt), "default_w": mw(dflt),
            "min_w": mw(rng[0]), "max_w": mw(rng[1])}


def _set(watts: float, runner, index: int = 0) -> None:
    r = runner(["nvidia-smi", "-i", str(index), "-pl", f"{watts:.0f}"], capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()
        raise PowerLimitError(f"could not set the GPU power limit to {watts:.0f} W ({msg}). "
                              "This needs an admin (Windows) or root (Linux) shell, and some "
                              "laptop GPUs do not allow it at all.")


class LimitApplied:
    """Set a power limit for the body; restore the original limit afterwards, always."""

    def __init__(self, watts: float, *, runner=subprocess.run, read_fn=None,
                 settle_s: float = 3.0, index: int = 0):
        self.watts, self.runner, self.read_fn, self.settle_s = watts, runner, read_fn, settle_s
        self.index = index
        self.read_fn = read_fn or (lambda: read_limits(index))
        self.original = None

    def __enter__(self):
        lim = self.read_fn()
        lo, hi = lim.get("min_w"), lim.get("max_w")
        if lo is not None and hi is not None and not lo <= self.watts <= hi:
            raise PowerLimitError(f"{self.watts} W is outside this GPU's range {lo:.0f}-{hi:.0f} W")
        if lim.get("management_w") is None:
            raise PowerLimitError("this GPU does not report its software power limit (nvidia-smi "
                                  "shows power.limit [N/A]; common on laptops, where the firmware "
                                  "sets the cap), so it could not be restored afterwards; not "
                                  "changing it. Compare laptop power modes instead: run "
                                  "power-sweep without --apply and pass --label.")
        self.original = lim["management_w"]
        try:
            _set(self.watts, self.runner, self.index)
            time.sleep(self.settle_s)
        except BaseException:
            self._restore()
            raise
        return self

    def _restore(self):
        if self.original is not None:
            _set(self.original, self.runner, self.index)

    def __exit__(self, *exc):
        self._restore()
        return False


def run_power_sweep(model: str, *, client=None, apply: bool = False, limits=DEFAULT_LIMITS,
                    label: str | None = None, concurrency=(1, 4), num_ctx: int = 4096,
                    runs: int = 2, num_predict: int = 128, temp_server: bool = False,
                    unload_main: bool = False, bench_fn=run_bench, runner=subprocess.run,
                    read_fn=read_limits, settle_s: float = 3.0, cancel=None, progress=None,
                    temp_server_factory=TempServer) -> dict:
    client = client or OllamaClient()
    loaded_before = [m.get("name") for m in client.ps()]
    rows, notes = [], []
    plan = list(limits) if apply else [None]
    if apply:
        lim = read_fn()
        lo, hi = lim.get("min_w"), lim.get("max_w")
        if lo is not None and hi is not None:
            skipped = [w for w in plan if not lo <= w <= hi]
            plan = [w for w in plan if lo <= w <= hi]
            if skipped:
                notes.append(f"Skipped {', '.join(f'{w:g}' for w in skipped)} W: outside this "
                             f"GPU's range {lo:.0f}-{hi:.0f} W.")
    total, done = len(plan) * len(concurrency), 0

    use_temp = False
    if temp_server and max(concurrency) > 1:
        user_loaded = [m.get("name") for m in client.ps()]
        if user_loaded and not unload_main:
            notes.append(f"Models are loaded in your main Ollama ({', '.join(user_loaded)}); "
                         "rows run on your main server instead of temp servers. "
                         "Pass unload_main to unload them first.")
        else:
            for m in user_loaded:
                client.unload(m)
                notes.append(f"Unloaded {m} from your main server (unload_main).")
            use_temp = True

    stop = False
    try:
        for c in concurrency:
            if stop:
                break
            with contextlib.ExitStack() as stack:
                target = client
                if use_temp:
                    # Ollama reserves KV for every parallel slot, so OLLAMA_NUM_PARALLEL must
                    # equal this row's stream count or single-stream rows pay for unused slots.
                    try:
                        target = stack.enter_context(temp_server_factory(num_parallel=c)).client
                    except (OllamaError, OSError) as e:
                        notes.append(f"Temporary server unavailable ({e}); using your main server.")
                for watts in plan:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    try:
                        ctx = (LimitApplied(watts, runner=runner, read_fn=read_fn,
                                            settle_s=settle_s) if apply else contextlib.nullcontext())
                        with ctx:
                            shown = watts if apply else (read_fn().get("current_w") or 0)
                            lab = f"{shown:.0f} W{' ' + label if label else ''}, streams={c}"
                            try:
                                r = bench_fn(model, client=target, options={"num_ctx": num_ctx},
                                             concurrency=c, cleanup=False, cancel=cancel,
                                             runs=runs, num_predict=num_predict)
                            except OllamaError as e:
                                notes.append(f"{lab}: {e}")
                                continue
                            finally:
                                done += 1
                                if progress:
                                    progress(done, total, lab)
                            r.update(label=lab, target_limit_w=watts, power_mode_label=label)
                            rows.append(r)
                    except PowerLimitError as e:
                        notes.append(str(e))
                        stop = True
                        break
                if target is not client:
                    with contextlib.suppress(OllamaError):
                        for m in target.ps():
                            target.unload(m.get("name"))
    finally:
        for m in client.ps():
            if m.get("name") not in loaded_before:
                with contextlib.suppress(OllamaError):
                    client.unload(m.get("name"))
    if not apply:
        notes.append("Measured at the current power limit only. To compare, rerun under another "
                     "laptop power mode with --label, or run `tokenwatt power-sweep --apply` "
                     "yourself in an admin shell (it restores the original limit afterwards).")
    return {"kind": "power_sweep", "model": model, "rows": rows, "notes": notes,
            "applied": apply}
