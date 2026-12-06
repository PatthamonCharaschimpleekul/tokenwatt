"""NVIDIA GPU facts and energy measurement via NVML (nvidia-ml-py)."""

from __future__ import annotations

import os
import threading
import time

SW_POWER_CAP = 0x4  # nvmlClocksEventReasonSwPowerCap


def _load_nvml():
    """Return an initialised pynvml module, or None if NVML is unavailable."""
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml
    except Exception:
        return None


def peak_gbps(mem_clock_mhz: float, bus_bits: int) -> float:
    """Theoretical DRAM bandwidth in GB/s: clock x 2 (DDR) x bus width / 8."""
    return mem_clock_mhz * 1e6 * 2 * bus_bits / 8 / 1e9


def integrate(samples: list[tuple[float, float]]) -> float:
    """Trapezoid integral of (time_s, watts) samples -> joules."""
    return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in zip(samples, samples[1:]))


def _try(f, default=None):
    try:
        return f()
    except Exception:
        return default


def gpu_info(index: int = 0) -> dict:
    nv = _load_nvml()
    if nv is None:
        return {"available": False, "reason": "NVML not available (no NVIDIA GPU or driver)."}
    try:
        h = nv.nvmlDeviceGetHandleByIndex(index)
        name = nv.nvmlDeviceGetName(h)
    except Exception as e:
        return {"available": False, "reason": f"NVML could not open GPU {index}: {e}"}
    name = name.decode() if isinstance(name, bytes) else name
    bus = _try(lambda: nv.nvmlDeviceGetMemoryBusWidth(h))
    mem_clk = _try(lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM))
    override = os.environ.get("TOKENWATT_PEAK_GBPS")
    if override:
        peak, peak_src = float(override), "TOKENWATT_PEAK_GBPS"
    elif bus and mem_clk:
        peak, peak_src = peak_gbps(mem_clk, bus), "nvml: max_mem_clock x 2 x bus_width / 8"
    else:
        peak, peak_src = None, "unknown; set TOKENWATT_PEAK_GBPS"
    limit = _try(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h))
    rng = _try(lambda: nv.nvmlDeviceGetPowerManagementLimitConstraints(h))
    return {
        "available": True,
        "name": name,
        "driver": _try(lambda: (lambda d: d.decode() if isinstance(d, bytes) else d)(
            nv.nvmlSystemGetDriverVersion())),
        "vram_bytes": _try(lambda: nv.nvmlDeviceGetMemoryInfo(h).total),
        "bus_width_bits": bus,
        "max_mem_clock_mhz": mem_clk,
        "max_sm_clock_mhz": _try(lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)),
        "peak_gbps": peak,
        "peak_source": peak_src,
        "power_limit_w": limit / 1000 if limit else None,
        "power_limit_range_w": [v / 1000 for v in rng] if rng else None,
        "energy_counter": _try(lambda: nv.nvmlDeviceGetTotalEnergyConsumption(h)) is not None,
    }


class PowerMeter:
    """Context manager measuring GPU energy over its body.

    Uses the NVML total-energy counter when supported, else integrates sampled
    power. Always samples power/clocks in a thread for avg/peak figures.
    """

    def __init__(self, interval_s: float = 0.05, index: int = 0):
        self.interval_s = interval_s
        self.index = index
        self.result: dict = {}

    def __enter__(self):
        self._nv = _load_nvml()
        self._samples: list[tuple[float, float]] = []
        self._sm: list[float] = []
        self._mutil: list[float] = []
        self._memclk: list[float] = []
        self._capped: list[bool] = []
        self._t0 = time.perf_counter()
        if self._nv is None:
            return self
        self._h = self._nv.nvmlDeviceGetHandleByIndex(self.index)
        self._e0 = _try(lambda: self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h))
        self._stop = threading.Event()
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _sample(self):
        nv, h = self._nv, self._h
        w = _try(lambda: nv.nvmlDeviceGetPowerUsage(h))
        if w is not None:
            self._samples.append((time.perf_counter(), w / 1000))
        sm = _try(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
        if sm is not None:
            self._sm.append(sm)
        mc = _try(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
        if mc is not None:
            self._memclk.append(mc)
        reasons = _try(lambda: nv.nvmlDeviceGetCurrentClocksEventReasons(h))
        if reasons is None:  # older drivers/bindings
            reasons = _try(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
        if reasons is not None:
            self._capped.append(bool(reasons & SW_POWER_CAP))
        u = _try(lambda: nv.nvmlDeviceGetUtilizationRates(h).memory)
        if u is not None:
            self._mutil.append(u)

    def _run(self):
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __exit__(self, *exc):
        seconds = time.perf_counter() - self._t0
        if self._nv is None:
            self.result = {"joules": None, "seconds": seconds, "avg_w": None, "peak_w": None,
                           "samples": 0, "method": "none", "avg_sm_clock_mhz": None,
                           "avg_mem_util_pct": None, "sampled_seconds": 0.0,
                           "avg_mem_clock_mhz": None, "power_capped_frac": None}
            return False
        self._stop.set()
        self._thread.join()
        self._sample()
        e1 = _try(lambda: self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h))
        s = self._samples
        sampled_s = s[-1][0] - s[0][0] if len(s) > 1 else 0.0
        sampled_j = integrate(s)
        if self._e0 is not None and e1 is not None and e1 >= self._e0:
            joules, method = (e1 - self._e0) / 1000, "counter"
        elif len(s) > 1:
            joules, method = sampled_j, "sampled"
        else:
            joules, method = None, "none"
        watts = [w for _, w in s]
        self.result = {
            "joules": joules,
            "seconds": seconds,
            "avg_w": sampled_j / sampled_s if sampled_s > 0 else (watts[0] if watts else None),
            "peak_w": max(watts) if watts else None,
            "samples": len(s),
            "method": method,
            "avg_sm_clock_mhz": sum(self._sm) / len(self._sm) if self._sm else None,
            "avg_mem_util_pct": sum(self._mutil) / len(self._mutil) if self._mutil else None,
            "sampled_seconds": sampled_s,
            "avg_mem_clock_mhz": sum(self._memclk) / len(self._memclk) if self._memclk else None,
            "power_capped_frac": sum(self._capped) / len(self._capped) if self._capped else None,
        }
        return False


def measure_idle(seconds: float = 2.0) -> float | None:
    """Average GPU power (W) while nothing of ours runs."""
    with PowerMeter(interval_s=0.1) as m:
        time.sleep(seconds)
    r = m.result
    if r["method"] == "none":
        return None
    return r["joules"] / r["seconds"] if r["joules"] is not None and r["seconds"] > 0 else r["avg_w"]
