import pytest

from fakes import FAKE_GPU, NO_GPU, CappedMeter, FakeClient, FakeMeter, NoneMeter
from tokenwatt import bench, history, report
from tokenwatt.ollama import OllamaError


def _run(client, **kw):
    kw.setdefault("meter_factory", FakeMeter)
    kw.setdefault("info_fn", lambda: FAKE_GPU)
    kw.setdefault("idle_fn", lambda s: 10.0)
    return bench.run_bench("qwen3:8b", client=client, **kw)


def test_speed_energy_and_co2(monkeypatch):
    monkeypatch.delenv("TOKENWATT_GRID_G_PER_KWH", raising=False)
    r = _run(FakeClient())
    assert r["decode_tps"] == pytest.approx(100.0)
    assert r["joules_per_token"] == pytest.approx(0.5)  # 64 J / 128 tokens
    assert r["grid_g_per_kwh"] == 475.0
    assert r["co2_g_per_mtok"] == pytest.approx(0.5 * 1e6 / 3.6e6 * 475)
    # above idle: (64 - 10 W * 1.3 s) / 128
    assert r["joules_per_token_above_idle"] == pytest.approx((64 - 13) / 128)
    assert r["energy_method"] == "counter"
    assert r["roofline"]["verdict"] in {"memory_bound", "memory_bound_near_peak"}
    assert len(r["runs"]) == 3


def test_fixed_sampling_options():
    c = FakeClient()
    _run(c, options={"num_ctx": 4096})
    opts = c.generated[-1][1]
    assert opts["temperature"] == 0 and opts["seed"] == 42 and opts["num_ctx"] == 4096
    # 1 warm-up + 3 runs
    assert len(c.generated) == 4


def test_unloads_only_models_it_loaded():
    c = FakeClient()
    r = _run(c)
    assert c.unloaded == ["qwen3:8b"] and r["unloaded"] == ["qwen3:8b"]
    c2 = FakeClient(loaded=["qwen3:8b"])
    r2 = _run(c2)
    assert c2.unloaded == [] and r2["unloaded"] == []


def test_cleanup_false_keeps_model():
    c = FakeClient()
    _run(c, cleanup=False)
    assert c.unloaded == []


def test_no_gpu_still_reports_speed():
    r = _run(FakeClient(), meter_factory=NoneMeter, info_fn=lambda: NO_GPU, idle_fn=lambda s: None)
    assert r["decode_tps"] == pytest.approx(100.0)
    assert r["joules_per_token"] is None and r["co2_g_per_mtok"] is None
    assert r["roofline"]["verdict"] == "unknown_peak"


def test_offload_flagged():
    r = _run(FakeClient(vram_fraction=0.6))
    assert r["roofline"]["verdict"] == "cpu_offload"


def test_concurrency_aggregate():
    r = _run(FakeClient(), concurrency=4)
    assert r["concurrency"] == 4
    assert r["generated_tokens"] == 4 * 128
    assert r["joules_per_token"] == pytest.approx(64 / 512)


def test_missing_model_raises_friendly():
    with pytest.raises(OllamaError, match="ollama pull"):
        bench.run_bench("nope:1b", client=FakeClient(), meter_factory=FakeMeter,
                        info_fn=lambda: FAKE_GPU, idle_fn=lambda s: 10.0)


def test_cancel_before_runs():
    import threading
    ev = threading.Event()
    ev.set()
    c = FakeClient()
    with pytest.raises(bench.Cancelled):
        _run(c, cancel=ev)
    assert c.unloaded == ["qwen3:8b"] or c.generated == []


def test_history_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENWATT_HOME", str(tmp_path))
    history.append({"model": "a"})
    history.append({"model": "b"})
    assert [r["model"] for r in history.read(10)] == ["a", "b"]
    assert [r["model"] for r in history.read(1)] == ["b"]


def test_history_skips_corrupt_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENWATT_HOME", str(tmp_path))
    (tmp_path / "history.jsonl").write_text('{"model":"a"}\nnot json\n', encoding="utf-8")
    assert [r["model"] for r in history.read(10)] == ["a"]


def test_table_renders():
    r = _run(FakeClient())
    t = report.format_table([r])
    assert "qwen3:8b" in t and "J/token" in t and "475" in t


def test_power_cap_detected():
    r = _run(FakeClient(), meter_factory=CappedMeter)
    assert r["power_capped_frac"] == 1.0
    assert r["roofline"]["verdict"] == "power_capped"


def test_moe_uses_active_bytes():
    from fakes import QWEN3MOE_INFO
    dense = _run(FakeClient())
    moe = _run(FakeClient(model_info=QWEN3MOE_INFO))
    assert moe["roofline"]["bytes_per_token"] < 0.2 * dense["roofline"]["bytes_per_token"]
    assert any("expert" in n for n in moe["roofline"]["notes"])


def test_no_gpu_is_not_called_offload():
    r = _run(FakeClient(vram_fraction=0.0), meter_factory=NoneMeter, info_fn=lambda: NO_GPU,
             idle_fn=lambda s: None)
    assert r["roofline"]["verdict"] != "cpu_offload"


def test_bench_reports_mem_clock_ratio():
    info = dict(FAKE_GPU, max_mem_clock_mhz=28002)  # FakeMeter reports 14001
    r = _run(FakeClient(), info_fn=lambda: info)
    assert r["max_mem_clock_mhz"] == 28002
    assert r["roofline"]["pct_of_peak_at_mem_clock"] == pytest.approx(
        r["roofline"]["pct_of_peak"] * 2)
