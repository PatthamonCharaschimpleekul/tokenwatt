import time

import pytest

from tokenwatt import gpu


class FakeNVML:
    """Minimal pynvml stand-in. energy=None simulates an unsupported counter."""

    NVML_CLOCK_MEM = 2
    NVML_CLOCK_SM = 1

    class NVMLError(Exception):
        pass

    def __init__(self, energy=True, power_w=20.0, reasons=0):
        self.reasons = reasons
        self._energy_mj = 1_000_000 if energy else None
        self.power_w = power_w

    def nvmlInit(self): pass
    def nvmlShutdown(self): pass
    def nvmlDeviceGetHandleByIndex(self, i): return object()
    def nvmlDeviceGetName(self, h): return "Fake GPU"
    def nvmlDeviceGetMemoryBusWidth(self, h): return 192
    def nvmlDeviceGetMaxClockInfo(self, h, kind): return 14001 if kind == 2 else 3090
    def nvmlDeviceGetClockInfo(self, h, kind): return 2000
    def nvmlDeviceGetMemoryInfo(self, h):
        return type("M", (), {"total": 12 * 2**30, "used": 2**30})()
    def nvmlDeviceGetEnforcedPowerLimit(self, h): return 55_000
    def nvmlDeviceGetPowerManagementLimitConstraints(self, h): return [5_000, 140_000]
    def nvmlDeviceGetPowerUsage(self, h): return int(self.power_w * 1000)
    def nvmlDeviceGetCurrentClocksEventReasons(self, h):
        return self.reasons

    def nvmlDeviceGetUtilizationRates(self, h):
        return type("U", (), {"gpu": 50, "memory": 80})()

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        if self._energy_mj is None:
            raise self.NVMLError("Not Supported")
        self._energy_mj += 5_000  # +5 J per read
        return self._energy_mj


def test_peak_gbps_matches_gddr7_spec():
    assert gpu.peak_gbps(14001, 192) == pytest.approx(672.048)


def test_trapezoid_integration():
    assert gpu.integrate([(0.0, 10.0), (1.0, 30.0)]) == pytest.approx(20.0)
    assert gpu.integrate([(0.0, 10.0)]) == 0.0


def test_peak_override(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: FakeNVML())
    monkeypatch.setenv("TOKENWATT_PEAK_GBPS", "500")
    assert gpu.gpu_info()["peak_gbps"] == 500.0


def test_gpu_info_with_fake(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: FakeNVML())
    monkeypatch.delenv("TOKENWATT_PEAK_GBPS", raising=False)
    info = gpu.gpu_info()
    assert info["available"] is True
    assert info["peak_gbps"] == pytest.approx(672.048)
    assert info["power_limit_w"] == 55.0
    assert info["energy_counter"] is True


def test_no_nvml(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: None)
    info = gpu.gpu_info()
    assert info["available"] is False and info["reason"]
    with gpu.PowerMeter() as m:
        pass
    assert m.result["method"] == "none"
    assert m.result["joules"] is None
    assert gpu.measure_idle(0.01) is None


def test_meter_uses_counter(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: FakeNVML(energy=True))
    with gpu.PowerMeter(interval_s=0.01) as m:
        time.sleep(0.05)
    assert m.result["method"] == "counter"
    assert m.result["joules"] == pytest.approx(5.0)
    assert m.result["avg_w"] == pytest.approx(20.0)


def test_meter_falls_back_to_sampling(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: FakeNVML(energy=False, power_w=40.0))
    with gpu.PowerMeter(interval_s=0.01) as m:
        time.sleep(0.1)
    r = m.result
    assert r["method"] == "sampled"
    assert r["samples"] >= 2
    # 40 W over the sampled window
    assert r["joules"] == pytest.approx(40.0 * r["sampled_seconds"], rel=1e-6)


def test_meter_reports_power_cap_and_mem_clock(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: FakeNVML(reasons=0x4))
    with gpu.PowerMeter(interval_s=0.01) as m:
        time.sleep(0.05)
    assert m.result["power_capped_frac"] == 1.0
    assert m.result["avg_mem_clock_mhz"] == 2000


def test_meter_no_power_cap(monkeypatch):
    monkeypatch.setattr(gpu, "_load_nvml", lambda: FakeNVML(reasons=0x1))  # idle bit only
    with gpu.PowerMeter(interval_s=0.01) as m:
        time.sleep(0.03)
    assert m.result["power_capped_frac"] == 0.0
