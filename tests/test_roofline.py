import pytest

from tokenwatt import roofline

QWEN3_INFO = {
    "general.architecture": "qwen3",
    "qwen3.block_count": 36,
    "qwen3.attention.head_count": 32,
    "qwen3.attention.head_count_kv": 8,
    "qwen3.attention.key_length": 128,
    "qwen3.attention.value_length": 128,
    "qwen3.embedding_length": 4096,
}


def test_kv_bytes_qwen3():
    # 36 layers x 8 kv heads x (128 K + 128 V) x 2 bytes
    assert roofline.kv_bytes_per_token(QWEN3_INFO) == 147456


def test_kv_bytes_defaults_head_dim():
    info = {k: v for k, v in QWEN3_INFO.items() if "_length" not in k or "embedding" in k}
    # head dim = 4096 / 32 = 128 -> same result
    assert roofline.kv_bytes_per_token(info) == 147456


def test_kv_bytes_missing_keys():
    assert roofline.kv_bytes_per_token({"general.architecture": "x"}) is None
    assert roofline.kv_bytes_per_token({}) is None


def test_bytes_per_token_with_kv():
    assert roofline.decode_bytes_per_token(1000, 10, 50.0) == 1500
    assert roofline.decode_bytes_per_token(1000, None, 50.0) == 1000


def test_analyze_near_peak():
    a = roofline.analyze(5e9, None, 0, 100, 672.0, 1.0)
    assert a["effective_gbps"] == pytest.approx(500.0)
    assert a["pct_of_peak"] == pytest.approx(500 / 672 * 100)
    assert a["verdict"] == "memory_bound_near_peak"
    assert any("KV" in n for n in a["notes"])  # weights-only note


def test_analyze_offload_wins():
    a = roofline.analyze(5e9, None, 0, 100, 672.0, 0.7)
    assert a["verdict"] == "cpu_offload"


def test_analyze_bands():
    assert roofline.analyze(1e9, None, 0, 300, 672.0, 1.0)["verdict"] == "memory_bound"
    assert roofline.analyze(1e9, None, 0, 100, 672.0, 1.0)["verdict"] == "underutilized"


def test_analyze_no_peak():
    a = roofline.analyze(1e9, None, 0, 100, None, 1.0)
    assert a["pct_of_peak"] is None and a["verdict"] == "unknown_peak"


def test_co2():
    assert roofline.co2_grams(3.6e6, 475) == pytest.approx(475.0)


def test_grid_factor_env(monkeypatch):
    monkeypatch.delenv("TOKENWATT_GRID_G_PER_KWH", raising=False)
    assert roofline.grid_factor() == 475.0
    monkeypatch.setenv("TOKENWATT_GRID_G_PER_KWH", "420")
    assert roofline.grid_factor() == 420.0


def test_power_capped_verdict_after_offload():
    a = roofline.analyze(1e9, None, 0, 100, 672.0, 1.0, power_capped=True)
    assert a["verdict"] == "power_capped"
    assert roofline.analyze(1e9, None, 0, 100, 672.0, 0.5, power_capped=True)["verdict"] == "cpu_offload"


def test_moe_active_fraction():
    from fakes import QWEN3MOE_INFO
    f = roofline.active_weight_fraction(QWEN3MOE_INFO)
    # ~3.3B active of 30.5B
    assert 0.09 < f < 0.12


def test_dense_active_fraction_is_none():
    assert roofline.active_weight_fraction(QWEN3_INFO) is None


def test_moe_without_enough_keys_hides_pct():
    info = {"general.architecture": "x", "x.expert_count": 64}
    assert roofline.active_weight_fraction(info) == "unknown"


def test_pct_at_observed_mem_clock():
    a = roofline.analyze(1e9, None, 0, 300, 600.0, 1.0, mem_clock_ratio=0.5)
    assert a["pct_of_peak"] == pytest.approx(50.0)
    assert a["pct_of_peak_at_mem_clock"] == pytest.approx(100.0)
    assert roofline.analyze(1e9, None, 0, 300, 600.0, 1.0)["pct_of_peak_at_mem_clock"] is None
