import json

from fakes import FAKE_GPU, FakeClient, FakeMeter
from tokenwatt import bench, export


def _rec():
    r = bench.run_bench("qwen3:8b", client=FakeClient(base_url="http://myhost.lan:11434"),
                        meter_factory=FakeMeter, info_fn=lambda: FAKE_GPU,
                        idle_fn=lambda s: 10.0, runs=1)
    r["label"] = "num_ctx=4096"
    r["secret_field"] = "C:/Users/someone/private"
    return r


def test_whitelist_drops_identifying_fields():
    out = export.anonymize([_rec()])
    row = out["rows"][0]
    blob = json.dumps(out)
    assert "myhost" not in blob and "someone" not in blob
    assert "server" not in row and "loaded_before" not in row and "secret_field" not in row
    assert row["model"] == "qwen3:8b" and row["joules_per_token"] == 0.5
    assert len(row["date"]) == 10  # YYYY-MM-DD, no time of day
    assert set(row["roofline"]) <= export.ROOFLINE_KEYS


def test_sweep_records_are_flattened():
    sweep_rec = {"kind": "sweep", "rows": [_rec(), _rec()]}
    assert len(export.anonymize([sweep_rec, _rec()])["rows"]) == 3


def test_write(tmp_path):
    p = tmp_path / "x.json"
    n = export.write([_rec()], p)
    assert n == 1 and json.loads(p.read_text(encoding="utf-8"))["rows"]
