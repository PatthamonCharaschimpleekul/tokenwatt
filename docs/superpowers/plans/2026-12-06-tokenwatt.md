# tokenwatt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Claude Code plugin + CLI that measures local Ollama LLM decode against the GPU's memory-bandwidth roofline, with real energy (J/token) and CO₂, and sweeps compute-for-bytes knobs.

**Architecture:** Pure-Python package `src/tokenwatt/`. Thin I/O adapters (`gpu.py` for NVML, `ollama.py` for HTTP) behind small interfaces, so `bench`/`sweep`/`roofline` logic is unit-tested with fakes. `server.py` (FastMCP) and `cli.py` are thin shells over the same functions.

**Tech Stack:** Python ≥3.10, `mcp` (FastMCP), `nvidia-ml-py`, stdlib `urllib`/`threading`/`subprocess`, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-06-tokenwatt-design.md`

## Global Constraints

- Runtime deps only: `mcp`, `nvidia-ml-py`. No torch, no httpx (stdlib `urllib.request`).
- Never pull models, never restart/reconfigure the user's Ollama, never change GPU power/clocks.
- Temp server only with explicit `temp_server=True`; unloading main-server models only with `unload_main=True`.
- Peak BW = max_mem_clock_MHz × 1e6 × 2 × bus_width_bits / 8 (owner GPU: 14001, 192 → 672.0 GB/s), override via `TOKENWATT_PEAK_GBPS`.
- Grid factor env `TOKENWATT_GRID_G_PER_KWH`, default 475; every report prints the factor.
- Bench: 1 warm-up + `runs=3`, `temperature 0`, `seed 42`, fixed prompt, `num_predict=128` default; median reported.
- Sweep job: time budget default 900 s; `bench` target ≤ ~2 min.
- History: JSONL at `~/.tokenwatt/history.jsonl` (override `TOKENWATT_HOME`).
- Windows + Linux. MIT license.
- Ollama base URL from `OLLAMA_HOST` (default `http://127.0.0.1:11434`); localhost requests must bypass any system proxy (owner runs a local proxy) → use `urllib` opener with `ProxyHandler({})`.

## Review Focus

1. No NVIDIA GPU / NVML missing → `gpu_info` returns `{"available": False, "reason": ...}`; bench still runs and reports speed without energy (test in Task 2, Task 4).
2. Ollama not running / model not pulled → clear error string naming the model and `ollama pull <model>` as the user's own action, no traceback (Task 3).
3. Model partly offloaded to CPU (`size_vram < size` in `/api/ps`) → verdict "cpu_offload" outranks % of peak (Task 3 roofline test).
4. Energy counter unsupported → trapezoid integration of power samples, `method="sampled"` (Task 2).
5. Sweep cancelled or erroring mid-run → temp server process terminated and models tokenwatt loaded are unloaded (Task 5).

---

### Task 1: Repo skeleton

**Files:** Create `pyproject.toml`, `LICENSE`, `.gitignore`, `src/tokenwatt/__init__.py`, `tests/conftest.py`.

- [ ] `pyproject.toml`: name `tokenwatt`, version `0.1.0`, `requires-python >=3.10`, deps above, script `tokenwatt = "tokenwatt.cli:main"`, `tokenwatt-mcp = "tokenwatt.server:main"`, hatchling build, dev group `pytest`.
- [ ] `uv sync` then `uv run pytest` → "no tests ran" exit 5 is fine.
- [ ] `git init`, commit.

### Task 2: GPU + energy (`gpu.py`)

**Interfaces — Produces:**
- `gpu_info() -> dict` keys: `available, name, vram_bytes, bus_width_bits, max_mem_clock_mhz, max_sm_clock_mhz, peak_gbps, power_limit_w, power_limit_range_w, energy_counter`.
- `peak_gbps(mem_clock_mhz: float, bus_bits: int) -> float`.
- `class PowerMeter(interval_s=0.05)`: context manager; after exit `.result -> dict` keys `joules, seconds, avg_w, peak_w, samples, method ("counter"|"sampled"|"none"), avg_sm_clock_mhz, avg_mem_util_pct`.
- `measure_idle(seconds=2.0) -> float | None` (watts).
- Internal seam: module-level `_nvml` loader so tests inject a fake.

- [ ] Tests `tests/test_gpu.py`: `peak_gbps(14001,192) == pytest.approx(672.048)`; trapezoid: fake samples (t,W) [(0,10),(1,30)] → 20 J; fake NVML without energy counter → method `"sampled"`; no NVML → `gpu_info()["available"] is False` and `PowerMeter` method `"none"`.
- [ ] Implement; run tests pass; commit.

### Task 3: Ollama client + roofline (`ollama.py`, `roofline.py`)

**Interfaces — Produces:**
- `class OllamaClient(base_url: str | None = None, timeout=600)`: `version()`, `tags() -> list[dict]`, `show(model) -> dict`, `ps() -> list[dict]`, `generate(model, prompt, options: dict, keep_alive=None) -> dict` (non-stream), `unload(model)`. Raises `OllamaError(msg)` with friendly text (connection refused → "Ollama is not running at <url>"; 404 model → "model '<m>' is not pulled; run `ollama pull <m>` yourself").
- `roofline.kv_bytes_per_token(model_info: dict, kv_dtype_bytes=2.0) -> int | None` = `2 × block_count × head_count_kv × (key_length+value_length)/2 × dtype` using `<arch>.*` keys; `key_length` default `embedding_length/head_count`; None if keys missing.
- `roofline.decode_bytes_per_token(weight_bytes: int, kv_per_token: int | None, ctx_tokens: float) -> int`.
- `roofline.analyze(weight_bytes, kv_per_token, ctx_tokens, decode_tps, peak_gbps, vram_fraction) -> dict` keys `bytes_per_token, effective_gbps, pct_of_peak, verdict, notes:list[str]`. Verdict: `vram_fraction < 0.99 → "cpu_offload"`; `pct ≥ 60 → "memory_bound_near_peak"`; `pct ≥ 30 → "memory_bound"`; else `"underutilized"`.
- `roofline.co2_grams(joules, g_per_kwh) -> float`; `roofline.grid_factor() -> float`.
- Weight bytes = model file size from `tags()` (shortcut: includes embedding rows not read per token; note it in report).

- [ ] Tests: qwen3 info (block 36, kv heads 8, key/value 128) → `kv_bytes_per_token == 147456`; analyze(5e9,None,0,100,672,1.0) → effective 500 GB/s, verdict `memory_bound_near_peak`; vram_fraction 0.7 → `cpu_offload`; `co2_grams(3.6e6, 475) == 475`; OllamaClient against a local `http.server` fake: 404 → OllamaError message contains `ollama pull`, refused port → "not running".
- [ ] Implement; tests pass; commit.

### Task 4: Bench (`bench.py`, `history.py`)

**Interfaces — Consumes:** Task 2 `PowerMeter`, `measure_idle`, `gpu_info`; Task 3 client + roofline.
**Produces:**
- `run_bench(model, *, client=None, prompt=DEFAULT_PROMPT, num_predict=128, runs=3, options=None, concurrency=1, meter_factory=PowerMeter) -> dict` keys: `model, options, concurrency, runs:[...], decode_tps, prefill_tps, aggregate_tps, joules_per_token, avg_w, idle_w, energy_method, co2_g_per_mtok, grid_g_per_kwh, roofline:{...}, loaded_before, unloaded, timestamp`.
  - Records `ps()` first; warm-up generate excluded; each run in its own `PowerMeter`; concurrency N → N threads with same request, aggregate_tps = Σeval_count / wall; joules_per_token = joules / Σeval_count; `vram_fraction = size_vram/size` from `ps()` after warm-up.
  - Unloads the model at the end only if it wasn't in `loaded_before`.
- `history.append(rec: dict)`, `history.read(limit=20) -> list[dict]`.
- `format_table(results: list[dict]) -> str` (markdown) in `report.py`.

- [ ] Tests with `FakeClient` (fixed eval_count 128, eval_duration 1.28e9 → 100 tok/s) and `FakeMeter` (joules 64): decode_tps 100, joules_per_token 0.5, co2 computed with 475; model not loaded before → `unload` called; loaded before → not called; no GPU meter → energy fields None, still returns speed.
- [ ] Implement; tests pass; commit.

### Task 5: Sweep jobs + temp server (`sweep.py`)

**Produces:**
- `build_variants(model, client, *, ctx=(2048,8192), concurrency=(1,2,4), extra_models=()) -> list[dict]` each `{label, model, options, concurrency}`. Sibling quants = pulled tags with same name before `:` sharing family; when none, `suggest_quants(model) -> list[str]` returns tags (e.g. `qwen3:8b-q8_0`, `qwen3:8b-fp16`) with expected bytes ratio, nothing pulled.
- `class TempServer(port=None, num_parallel=4)`: context manager; starts `ollama serve` with env `OLLAMA_HOST=127.0.0.1:<free port>`, `OLLAMA_NUM_PARALLEL`; waits ≤30 s for `/api/version`; `.client`; always terminates (kill after 5 s).
- `class JobManager`: `start(fn, **kw) -> job_id`, `status(id) -> {state, progress, done, total, message}`, `result(id)`, `cancel(id)`. Thread + `threading.Event` cancel token passed to sweep.
- `run_sweep(model, *, client=None, budget_s=900, temp_server=False, unload_main=False, cancel=None, progress=None, bench_fn=run_bench) -> dict` keys `rows, skipped, parallel_detected, suggestions, notes`.
  - Concurrency rows: if `aggregate(2) < 1.2×aggregate(1)` → `parallel_detected=False`; with `temp_server` → if main `ps()` non-empty and not `unload_main` → note + skip; else run concurrency rows on TempServer.
  - Budget exceeded → remaining labels into `skipped`.
- `recommend(bench_or_sweep: dict) -> list[str]` (in `recommend.py`): offload → reduce ctx / smaller quant; memory-bound + flat concurrency → set `OLLAMA_NUM_PARALLEL`; KV share > 20% of bytes → `OLLAMA_KV_CACHE_TYPE=q8_0` + `OLLAMA_FLASH_ATTENTION=1`; memory_bound_near_peak → power-limit suggestion text with `nvidia-smi -pl` noting admin + user's own choice.

- [ ] Tests: budget 0 → all skipped; cancel event set → state `cancelled`, cleanup callback ran; fake bench flat aggregates → `parallel_detected False`; temp_server with main loaded and no unload_main → note contains "loaded"; no sibling quants → suggestions non-empty, no pull call on client; recommend offload → mentions `num_ctx`.
- [ ] Implement; tests pass; commit.

### Task 6: MCP server, CLI, skill, plugin packaging

**Files:** `src/tokenwatt/server.py`, `src/tokenwatt/cli.py`, `skills/tokenwatt/SKILL.md`, `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`, `.mcp.json`.

- MCP tools: `gpu_info()`, `list_models()`, `bench(model, num_predict=128, runs=3, num_ctx=None, concurrency=1)`, `sweep_start(model, budget_s=900, temp_server=False, unload_main=False)`, `job_status(job_id)`, `job_result(job_id)`, `job_cancel(job_id)`, `recommend(model)` (uses last history record), `history(limit=10)`. Each returns dict incl. a `table` markdown string where useful; errors returned as `{"error": msg}`.
- `.mcp.json`: `uv run --directory ${CLAUDE_PLUGIN_ROOT} tokenwatt-mcp`.
- CLI: `tokenwatt info|models|bench MODEL|sweep MODEL|history` with `--json`, `--temp-server`, `--budget`.
- SKILL.md: triggers + loop + safety rules (ask before pull, never system settings).

- [ ] Test: `tests/test_server.py` lists tools via FastMCP in-process and asserts the 9 names; `tokenwatt --help` exits 0.
- [ ] Implement; tests pass; commit.

### Task 7: Real-GPU verification

- [ ] `uv run tokenwatt info` on owner GPU → peak ≈ 672 GB/s, energy_counter True.
- [ ] `uv run tokenwatt bench qwen3:8b` → sane numbers (pct of peak 30–95%), energy method counter.
- [ ] `uv run tokenwatt sweep qwen3:8b --temp-server` → concurrency rows; check J/token trend; main server unchanged (`ollama ps` same before/after).
- [ ] Fix anything found; commit.

### Task 8: README, CI

- [ ] README (EN + Thai section): what/why, install (plugin marketplace + CLI), real demo table from Task 7, how numbers are derived, limits.
- [ ] `.github/workflows/ci.yml`: ubuntu + windows, uv, pytest.
- [ ] Commit. Ask owner before creating the GitHub repo / pushing.
