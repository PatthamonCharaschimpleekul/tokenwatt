# tokenwatt — design

Date: 2026-12-06. Status: draft for approval.

## Intent and the why

Running an LLM locally is limited by memory bandwidth, not compute: to make each
new token during decode, the GPU has to read every weight (plus the KV cache)
from VRAM again, while most of its compute units sit idle. Today most people only
see a "tokens/s" number. They can't tell whether they are near the hardware
limit, what to change, or how much electricity each token costs.

tokenwatt is an open-source **Claude Code plugin** (skill + MCP server, plus a
plain CLI) that runs a loop on the user's own NVIDIA GPU:

1. **Measure**: run a local LLM and record prefill/decode speed, GPU power and
   energy.
2. **Diagnose**: work out effective memory bandwidth and compare it with the
   GPU's peak bandwidth (a roofline view), then call the run memory-bound or not.
3. **Fix**: try knobs that trade compute for bytes (smaller quantization,
   concurrent streams/batching, context size, keeping layers on the GPU, etc.)
4. **Prove**: before/after table showing speed, joules per token, and grams of
   CO₂ per 1M tokens.

Green-AI angle: report energy and carbon as first-class numbers, and point out
that a memory-bound decode leaves compute idle, so throughput per watt can rise a
lot (batching, lower power limit) at almost no latency cost.

It's a fun side project from the owner. It should be new, useful and stable,
and it should run on the owner's own machine.

## Goals

- `git clone` (or `/plugin marketplace add <owner>/tokenwatt`) and it works in
  Claude Code: the MCP tools plus a skill that drives the measure→fix→prove loop.
- Same features from a plain CLI (`tokenwatt bench <model>`), for non-Claude users.
- Numbers come from real hardware readings, never estimates presented as
  measurements. Every derived number says how it was derived.
- Works with no PyTorch/CUDA toolkit: only Python + NVIDIA driver + Ollama.
- Stable: clean errors when there's no GPU, no Ollama, the model is missing, or
  energy counters aren't supported; never leaves the user's Ollama in a changed
  state.

## Non-goals (v1)

- Writing custom CUDA kernels.
- AMD/Intel/Apple GPUs.
- Training workloads or general PyTorch profiling.
- Hugging Face transformers / vLLM / llama.cpp backends (phase 2; keep a
  backend interface so they can be added).

## Anti-goals (failure even if it "works")

- Downloading models (multi-GB) or changing system/GPU settings without the user
  explicitly asking. Power-limit and clock changes are **recommendations only**
  in v1.
- Restarting or reconfiguring the user's Ollama server. Server-level env knobs
  (`OLLAMA_KV_CACHE_TYPE`, `OLLAMA_FLASH_ATTENTION`, `OLLAMA_NUM_PARALLEL`) are
  reported as suggestions with the expected effect, not applied.
- Fake precision: e.g. a CO₂ number without showing which grid factor was used.
- Heavy dependencies.

## Constraints

- Owner's machine: Windows 11, RTX 5070 Ti Laptop GPU (Blackwell, 12 GB GDDR7,
  192-bit, max mem clock 14001 MHz → ~672 GB/s peak), driver 591.97, Python 3.12,
  Ollama 0.40.19 with several models already pulled (gemma3:12b, qwen3:8b,
  deepseek-r1:14b, qwen3-coder 18 GB which does not fit in VRAM). The installed
  PyTorch is CPU-only, so tokenwatt must not need torch.
- Must also run on Linux.
- Runtime deps: `mcp` (the official Python SDK, FastMCP), `nvidia-ml-py` (NVML),
  `httpx` or stdlib for the Ollama HTTP API. Nothing else.
- License: MIT.

## How it works (decided)

### Measurement

- Talk to Ollama over its HTTP API (`/api/generate` non-streaming gives
  `prompt_eval_count/duration`, `eval_count/duration`; `/api/show` and `/api/ps`
  give model size, quantization, parameter count, and how much is in VRAM vs
  system RAM).
- While a request runs, a background thread samples NVML: power (W), SM and
  memory clocks, GPU and memory utilisation, VRAM used. Energy comes from
  NVML's total-energy counter (start/end difference) when supported, otherwise
  power samples are integrated over time (trapezoid). The report says which was
  used. Idle power is measured for ~2 s first, so both total and above-idle
  energy can be reported.
- Each bench: 1 warm-up run (model load is excluded), then N runs (default 3)
  with a fixed prompt and fixed `num_predict`, `temperature 0`, `seed`. Report
  median and spread.

### Diagnosis (roofline for decode)

- Bytes read per decode token ≈ resident model weight bytes + KV-cache bytes for
  the current context (from layer count, KV heads, head dim, and KV dtype when
  `/api/show` exposes them; otherwise weights only, and the report says so).
- Effective bandwidth = bytes per token × decode tokens/s.
- Peak bandwidth = NVML max memory clock × 2 × bus width / 8 (this matches the
  GDDR7 spec on the owner's GPU), overridable by config.
- Verdict: % of peak. Partial CPU offload (from `/api/ps`) is flagged as the
  main bottleneck, since system RAM is far slower.
- Prefill is reported separately (it's compute-bound; used for contrast).

### Fix (sweep)

Per-request knobs only, all reversible:
- Quantization variants **already pulled** locally of the same model family.
- `num_ctx` (KV size), `num_batch`, `num_gpu` (layers on GPU).
- Concurrency: N parallel requests (1, 2, 4, …) → aggregate tokens/s and
  J/token. This shows idle compute being put to work.
  - **Owner decision:** if the user's server queues requests (no real
    parallelism, detected by aggregate tokens/s staying flat, or from server
    env when readable), tokenwatt offers, on explicit opt-in per call
    (`temp_server=true`), to start a **separate temporary `ollama serve`** on a
    free port with `OLLAMA_NUM_PARALLEL` (and nothing else changed), using the
    same models directory. It is always stopped at the end, also on error or
    cancel. The user's main server is never restarted or reconfigured.
  - Claude's call: because two servers share 12 GB of VRAM, before starting the
    temp server tokenwatt checks the main server's `/api/ps`. If models are
    loaded there, it stops and reports this instead of unloading them on its
    own; unloading is a separate explicit opt-in (`unload_main=true`).

Quantization, **owner decision:** most users (the owner included) have only one
quant per model. So when no sibling quant is pulled, tokenwatt doesn't download
anything. It names specific tags to compare (e.g. `qwen3:8b-q8_0` next to the
default q4), with their size and the expected bandwidth effect (bytes per token
scale with bits per weight), and stops there until the user pulls them. For the
README demo, Claude asks the owner before pulling `qwen3:8b-q8_0` (~9 GB).

Each variant gets the same measurement; output is a ranked table on speed,
J/token and a combined "tokens per joule" view, with the trade-off (e.g. quality
risk of lower quant) written next to it.

Recommendations without applying them: server env knobs above, and power-limit
/ clock suggestions when the run is clearly memory-bound (sm clocks can drop
with little decode loss).

### Carbon

g CO₂ = kWh × grid factor (g/kWh). The factor comes from config/env
`TOKENWATT_GRID_G_PER_KWH`; default 475 (rough world average), and the report
prints the value used and how to change it.

### Surfaces

- **MCP tools** (names indicative): `gpu_info`, `list_models`, `bench`,
  `sweep`, `recommend`, `history`.
- **Skill** `SKILL.md`: tells Claude when to use it ("why is my local LLM slow",
  "how much power does my LLM use") and the loop: gpu_info → bench → diagnose →
  sweep → before/after summary → recommendations, plus the anti-goal rules
  (ask before pulling models; never touch system settings).
- **CLI**: `tokenwatt info | bench | sweep | history`, human table output and
  `--json`.
- Results appended to a JSONL history file in the user's home dir so before/after
  comparisons work across sessions.

### Packaging

- Repo is a Claude Code plugin and its own marketplace:
  `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`, `.mcp.json`,
  `skills/tokenwatt/SKILL.md`, Python package under `src/tokenwatt/`.
- README in English (with a Thai section): install, a real demo table from the
  owner's GPU, how numbers are derived, limits.

## Left to the builder

- Exact module layout, tool argument names, output formatting.
- How the MCP server is launched from `.mcp.json` (e.g. `uvx` vs `python -m`),
  as long as clone-and-use works on Windows and Linux.
- Test strategy: unit tests with faked NVML/Ollama responses so CI runs without a
  GPU, plus a manual real-GPU smoke run whose numbers go in the README.
- GitHub Actions CI (lint + unit tests).

### State and long runs (Claude's calls)

- "Unchanged Ollama" means: no server config touched, and the main server ends
  with the same set of loaded models it started with. tokenwatt records
  `/api/ps` before a run. At the end it unloads (`keep_alive: 0`) any model it
  loaded that wasn't loaded before. It doesn't try to reload models the run
  pushed out; the report lists them instead.
- `bench` is synchronous and kept short (default ≤ ~2 min). `sweep` runs as a
  background job: `sweep_start` returns a job id, `job_status` shows progress,
  `job_result` gives the table, and `job_cancel` stops it and cleans up (temp
  server, loaded models). Each sweep has a time budget (default 15 min) and
  skips the remaining variants when the budget runs out, saying so.

## Calls made by Claude (not discussed with the owner)

- Name `tokenwatt`.
- Ollama first because it's already installed with models and needs no torch.
- Default grid factor 475 g/kWh.
- Power-limit changes stay recommendation-only in v1.
- MIT license.
