import pytest

from fakes import FAKE_GPU, FakeClient, FakeMeter
from tokenwatt import bench, power


class Runner:
    """Records nvidia-smi calls; fail_on lets a given wattage fail like 'no admin'."""

    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = set(fail_on)

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        w = int(float(cmd[-1]))
        rc = 1 if w in self.fail_on else 0
        return type("R", (), {"returncode": rc, "stdout": "",
                              "stderr": "Insufficient Permissions" if rc else ""})()


LIMITS = {"current_w": 55.0, "management_w": 55.0, "default_w": 65.0, "min_w": 5.0, "max_w": 140.0}


def test_limit_applied_restores_original():
    r = Runner()
    with power.LimitApplied(30, runner=r, read_fn=lambda: LIMITS, settle_s=0):
        pass
    assert r.calls == [["nvidia-smi", "-i", "0", "-pl", "30"], ["nvidia-smi", "-i", "0", "-pl", "55"]]


def test_limit_applied_restores_on_error():
    r = Runner()
    with pytest.raises(RuntimeError):
        with power.LimitApplied(30, runner=r, read_fn=lambda: LIMITS, settle_s=0):
            raise RuntimeError("boom")
    assert r.calls[-1] == ["nvidia-smi", "-i", "0", "-pl", "55"]


def test_out_of_range_refused_without_calls():
    r = Runner()
    with pytest.raises(power.PowerLimitError, match="5-140"):
        with power.LimitApplied(200, runner=r, read_fn=lambda: LIMITS, settle_s=0):
            pass
    assert r.calls == []


def test_set_failure_message_mentions_admin_and_restores():
    r = Runner(fail_on={30})
    with pytest.raises(power.PowerLimitError, match="admin"):
        with power.LimitApplied(30, runner=r, read_fn=lambda: LIMITS, settle_s=0):
            pass
    assert r.calls[-1] == ["nvidia-smi", "-i", "0", "-pl", "55"]


def fake_bench(model, **kw):
    return bench.run_bench(model, meter_factory=FakeMeter, info_fn=lambda: FAKE_GPU,
                           idle_fn=lambda s: 10.0, **kw)


def test_power_sweep_observe_only_changes_nothing():
    r = Runner()
    out = power.run_power_sweep("qwen3:8b", client=FakeClient(), apply=False, label="balanced",
                                bench_fn=fake_bench, runner=r, read_fn=lambda: LIMITS,
                                concurrency=(1, 4), runs=1)
    assert r.calls == []
    assert [x["label"] for x in out["rows"]] == ["55 W balanced, streams=1",
                                                 "55 W balanced, streams=4"]
    assert all(x["power_mode_label"] == "balanced" for x in out["rows"])


def test_power_sweep_apply_sets_each_limit_then_restores():
    r = Runner()
    out = power.run_power_sweep("qwen3:8b", client=FakeClient(), apply=True, limits=(30, 90),
                                bench_fn=fake_bench, runner=r, read_fn=lambda: LIMITS,
                                concurrency=(1,), runs=1, settle_s=0)
    assert [c[-1] for c in r.calls] == ["30", "55", "90", "55"]
    assert [x["target_limit_w"] for x in out["rows"]] == [30, 90]


def test_power_sweep_skips_limits_outside_gpu_range():
    r = Runner()
    narrow = {**LIMITS, "min_w": 50.0, "max_w": 100.0}
    out = power.run_power_sweep("qwen3:8b", client=FakeClient(), apply=True, limits=(30, 90, 140),
                                bench_fn=fake_bench, runner=r, read_fn=lambda: narrow,
                                concurrency=(1,), runs=1, settle_s=0)
    assert [x["target_limit_w"] for x in out["rows"]] == [90]
    assert any("30, 140" in n and "50-100" in n for n in out["notes"])


def test_power_sweep_stops_on_set_failure_keeps_rows():
    r = Runner(fail_on={90})
    out = power.run_power_sweep("qwen3:8b", client=FakeClient(), apply=True, limits=(30, 90),
                                bench_fn=fake_bench, runner=r, read_fn=lambda: LIMITS,
                                concurrency=(1,), runs=1, settle_s=0)
    assert len(out["rows"]) == 1
    assert any("admin" in n for n in out["notes"])
    assert r.calls[-1] == ["nvidia-smi", "-i", "0", "-pl", "55"]


def test_temp_server_per_concurrency_level():
    """KV is reserved per parallel slot, so each stream count gets its own server."""
    seen = []

    class Temp:
        def __init__(self, num_parallel, **kw):
            seen.append(num_parallel)
            self.client = FakeClient(base_url=f"temp{num_parallel}")

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

    out = power.run_power_sweep("qwen3:8b", client=FakeClient(), apply=False, temp_server=True,
                                bench_fn=fake_bench, runner=Runner(), read_fn=lambda: LIMITS,
                                concurrency=(1, 4), runs=1, temp_server_factory=Temp)
    assert seen == [1, 4]
    assert [r["server"] for r in out["rows"]] == ["temp1", "temp4"]


def test_restores_management_limit_not_enforced():
    r = Runner()
    lim = {**LIMITS, "current_w": 55.0, "management_w": 65.0}
    with power.LimitApplied(30, runner=r, read_fn=lambda: lim, settle_s=0):
        pass
    assert r.calls[-1] == ["nvidia-smi", "-i", "0", "-pl", "65"]


def test_refuses_when_original_limit_unreadable():
    r = Runner()
    lim = {**LIMITS, "management_w": None}
    with pytest.raises(power.PowerLimitError, match="restored"):
        with power.LimitApplied(30, runner=r, read_fn=lambda: lim, settle_s=0):
            pass
    assert r.calls == []


def test_interrupt_during_settle_restores(monkeypatch):
    r = Runner()

    def boom(s):
        raise KeyboardInterrupt
    monkeypatch.setattr(power.time, "sleep", boom)
    with pytest.raises(KeyboardInterrupt):
        with power.LimitApplied(30, runner=r, read_fn=lambda: LIMITS, settle_s=1):
            pass
    assert r.calls[-1] == ["nvidia-smi", "-i", "0", "-pl", "55"]


def test_targets_given_gpu_index():
    r = Runner()
    with power.LimitApplied(30, runner=r, read_fn=lambda: LIMITS, settle_s=0, index=1):
        pass
    assert all(c[:3] == ["nvidia-smi", "-i", "1"] for c in r.calls)
