import threading
import time

import pytest

from fakes import FAKE_GPU, FakeClient, FakeMeter
from tokenwatt import bench, recommend, sweep


def fake_bench(model, **kw):
    """run_bench with fakes wired in; respects client/options/concurrency."""
    return bench.run_bench(model, meter_factory=FakeMeter, info_fn=lambda: FAKE_GPU,
                           idle_fn=lambda s: 10.0, runs=1, **{k: v for k, v in kw.items()
                                                              if k != "runs"})


class FakeTemp:
    instances = []

    def __init__(self, num_parallel=4, **kw):
        self.num_parallel = num_parallel
        self.client = FakeClient(parallel=True, base_url="temp")
        self.exited = False
        FakeTemp.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.exited = True
        return False


def _sweep(client, **kw):
    kw.setdefault("bench_fn", fake_bench)
    kw.setdefault("temp_server_factory", FakeTemp)
    return sweep.run_sweep("qwen3:8b", client=client, **kw)


def test_variants_without_siblings_suggest_quants():
    c = FakeClient()
    vs = sweep.build_variants("qwen3:8b", c)
    labels = [v["label"] for v in vs]
    assert labels[0] == "baseline"
    assert "num_ctx=4096" in labels and "num_ctx=8192" in labels
    sugg = sweep.suggest_quants("qwen3:8b", "Q4_K_M")
    assert "qwen3:8b-q8_0" in [s["tag"] for s in sugg]
    assert c.pulled == []


def test_sibling_quant_found():
    tags = [{"name": "qwen3:8b", "size": 5, "details": {"family": "qwen3", "parameter_size": "8.2B"}},
            {"name": "qwen3:8b-q8_0", "size": 9, "details": {"family": "qwen3", "parameter_size": "8.2B"}},
            {"name": "qwen3:0.6b", "size": 1, "details": {"family": "qwen3", "parameter_size": "751M"}},
            {"name": "gemma3:12b", "size": 8, "details": {"family": "gemma3"}}]
    vs = sweep.build_variants("qwen3:8b", FakeClient(tags=tags))
    assert "qwen3:8b-q8_0" in [v["model"] for v in vs]
    assert "gemma3:12b" not in [v["model"] for v in vs]
    assert "qwen3:0.6b" not in [v["model"] for v in vs]


def test_parallel_server_runs_concurrency_on_main():
    r = _sweep(FakeClient(parallel=True))
    assert r["parallel_detected"] is True
    labels = [x["label"] for x in r["rows"]]
    assert any(l.startswith("streams=4") for l in labels)
    assert FakeTemp.instances == [] or all(t.client.generated == [] for t in FakeTemp.instances)


def test_serial_server_without_temp_notes_it():
    r = _sweep(FakeClient(parallel=False))
    assert r["parallel_detected"] is False
    assert any("OLLAMA_NUM_PARALLEL" in n for n in r["notes"])


def test_serial_server_with_temp_uses_temp_and_exits():
    FakeTemp.instances.clear()
    r = _sweep(FakeClient(parallel=False), temp_server=True)
    assert FakeTemp.instances and FakeTemp.instances[-1].exited
    assert any("temp server" in x["label"] for x in r["rows"])


def test_temp_refuses_when_user_models_loaded():
    FakeTemp.instances.clear()
    c = FakeClient(parallel=False, loaded=["gemma3:12b"],
                   tags=[{"name": "qwen3:8b", "size": 5, "details": {"family": "qwen3"}},
                         {"name": "gemma3:12b", "size": 8, "details": {"family": "gemma3"}}])
    r = _sweep(c, temp_server=True)
    assert FakeTemp.instances == []
    assert any("loaded" in n and "unload_main" in n for n in r["notes"])
    assert "gemma3:12b" in c.loaded  # user's model untouched


def test_unload_main_opt_in():
    FakeTemp.instances.clear()
    c = FakeClient(parallel=False, loaded=["gemma3:12b"],
                   tags=[{"name": "qwen3:8b", "size": 5, "details": {"family": "qwen3"}},
                         {"name": "gemma3:12b", "size": 8, "details": {"family": "gemma3"}}])
    _sweep(c, temp_server=True, unload_main=True)
    assert "gemma3:12b" in c.unloaded and FakeTemp.instances


def test_cleanup_unloads_only_our_models():
    c = FakeClient(loaded=["other:1b"], tags=[
        {"name": "qwen3:8b", "size": 5, "details": {"family": "qwen3"}},
        {"name": "other:1b", "size": 1, "details": {"family": "x"}}])
    _sweep(c)
    assert "qwen3:8b" not in c.loaded and "other:1b" in c.loaded


def test_budget_zero_skips_everything():
    r = _sweep(FakeClient(), budget_s=0)
    assert r["rows"] == [] and len(r["skipped"]) >= 3


def test_job_manager_cancel_cleans_up():
    jm = sweep.JobManager()
    cleaned = threading.Event()

    def slow(cancel, progress):
        try:
            for i in range(100):
                if cancel.is_set():
                    raise bench.Cancelled()
                progress(i, 100, "working")
                time.sleep(0.01)
        finally:
            cleaned.set()

    jid = jm.start(slow)
    time.sleep(0.05)
    jm.cancel(jid)
    for _ in range(100):
        if jm.status(jid)["state"] != "running":
            break
        time.sleep(0.01)
    assert jm.status(jid)["state"] == "cancelled"
    assert cleaned.is_set()


def test_job_manager_result_and_error():
    jm = sweep.JobManager()
    ok = jm.start(lambda cancel, progress: {"x": 1})
    bad = jm.start(lambda cancel, progress: 1 / 0)
    time.sleep(0.1)
    assert jm.result(ok) == {"x": 1}
    assert jm.status(bad)["state"] == "error" and "division" in jm.status(bad)["message"]
    with pytest.raises(KeyError):
        jm.status("nope")


def test_temp_server_always_stops(monkeypatch):
    events = []

    class P:
        pid = 123
        def poll(self): return None
        def wait(self, timeout=None): events.append("wait")
        def terminate(self): events.append("terminate")
        def kill(self): events.append("kill")

    class C(FakeClient):
        def version(self): return "x"

    ts = sweep.TempServer(num_parallel=4, popen=lambda *a, **k: P(),
                          client_factory=lambda url: C(base_url=url))
    with pytest.raises(RuntimeError):
        with ts:
            raise RuntimeError("boom")
    assert events and ts.stopped


def test_recommend_offload_mentions_num_ctx():
    r = fake_bench("qwen3:8b", client=FakeClient(vram_fraction=0.6))
    tips = recommend.recommend(r)
    assert any("num_ctx" in t for t in tips)


def test_recommend_power_limit_is_suggestion_only():
    r = fake_bench("qwen3:8b", client=FakeClient())
    r["roofline"]["verdict"] = "memory_bound_near_peak"
    tips = " ".join(recommend.recommend(r))
    assert "nvidia-smi -pl" in tips and "does not change" in tips


def test_recommend_power_capped_says_raise_limit_not_lower():
    r = fake_bench("qwen3:8b", client=FakeClient())
    r["roofline"]["verdict"] = "power_capped"
    r["avg_sm_clock_mhz"] = 400.0
    tips = " ".join(recommend.recommend(r, power_limit_w=55.0, power_limit_range_w=[5, 140]))
    assert "power limit" in tips and "140" in tips
    assert "nvidia-smi -pl" not in tips


def test_progress_total_includes_temp_rows():
    seen = []
    _sweep(FakeClient(parallel=False), temp_server=True,
           progress=lambda d, t, m: seen.append((d, t)))
    assert all(d <= t for d, t in seen), seen
    assert seen[-1][0] == seen[-1][1]


def test_progress_total_when_streams_skipped():
    seen = []
    _sweep(FakeClient(parallel=False), progress=lambda d, t, m: seen.append((d, t)))
    assert seen[-1][0] == seen[-1][1]


def test_temp_server_cannot_see_models():
    class BlindTemp(FakeTemp):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.client = FakeClient(tags=[], base_url="temp")

    r = _sweep(FakeClient(parallel=False), temp_server=True, temp_server_factory=BlindTemp)
    assert any("OLLAMA_MODELS" in n for n in r["notes"])
    assert not any("ollama pull" in n for n in r["notes"])
    assert not any("temp server" in x["label"] for x in r["rows"])


@pytest.mark.parametrize("exc", [FileNotFoundError("ollama"), RuntimeError("port")])
def test_temp_server_start_failure_keeps_rows(exc):
    from tokenwatt.ollama import OllamaError

    def boom(**kw):
        raise exc if not isinstance(exc, RuntimeError) else OllamaError("did not start")

    r = _sweep(FakeClient(parallel=False), temp_server=True, temp_server_factory=boom)
    assert r["rows"] and any("temporary" in n for n in r["notes"])


def test_job_manager_busy():
    jm = sweep.JobManager()
    ev = threading.Event()
    jm.start(lambda cancel, progress: ev.wait(2))
    assert jm.busy()
    ev.set()
    time.sleep(0.05)
    assert not jm.busy()


def test_server_refuses_second_sweep(monkeypatch):
    from tokenwatt import server
    ev = threading.Event()
    monkeypatch.setattr(server.sweep, "run_sweep", lambda *a, **k: ev.wait(2) or {})
    first = server.sweep_start("qwen3:8b")
    second = server.sweep_start("qwen3:8b")
    ev.set()
    assert "job_id" in first and "error" in second


def test_sweep_temp_server_per_stream_count():
    FakeTemp.instances.clear()
    _sweep(FakeClient(parallel=False), temp_server=True)
    assert [t.num_parallel for t in FakeTemp.instances] == [1, 2, 4]


def test_recommend_power_capped_mentions_memory_clock_drop():
    r = fake_bench("qwen3:8b", client=FakeClient())
    r["roofline"]["verdict"] = "power_capped"
    r.update(avg_sm_clock_mhz=900.0, avg_mem_clock_mhz=9001.0, max_mem_clock_mhz=14001)
    tips = " ".join(recommend.recommend(r, power_limit_w=55.0))
    assert "memory clock" in tips and "9001" in tips and "full speed" not in tips
