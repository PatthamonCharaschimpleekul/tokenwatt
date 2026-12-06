---
name: tokenwatt
description: Diagnose and speed up local LLMs (Ollama) on NVIDIA GPUs, and measure their energy use. Use when the user asks why a local model is slow, how many tokens/s or watts it gets, whether it is memory-bandwidth bound, how to make it faster or greener, joules or CO2 per token, or wants to compare context sizes, quantizations or parallel streams.
---

# tokenwatt: measure → diagnose → fix → prove

LLM decode is memory-bandwidth bound: every new token re-reads all weights (plus the KV cache)
from VRAM while compute sits idle. tokenwatt measures how close a model gets to the GPU's
bandwidth limit, and what each token costs in energy. Use its MCP tools.

## Loop

1. `gpu_info` and `list_models`. No Ollama: say so and stop. No NVIDIA GPU: say energy and
   roofline need one, and continue with speed only.
2. `bench(model)` on the model the user cares about. Show the `table` as-is.
3. Explain the verdict in plain words:
   - `cpu_offload`: part of the model runs from system RAM. Usually the context window is too big
     (Ollama defaults to the model's full context). This is the biggest, easiest win.
   - `power_capped`: the GPU hit its power limit and the driver cut compute clocks (common on
     laptops), so the power budget, not bandwidth, sets the speed. Parallel streams and fewer
     bytes per token still lower J/token.
   - `memory_bound_near_peak`: at the bandwidth wall; only fewer bytes or more streams help.
   - `memory_bound`: bandwidth-limited with some headroom.
   - `underutilized`: something else is in the way (other GPU work, throttling, tiny model).
   - `unknown_peak`: peak bandwidth unknown (no NVIDIA GPU, or an MoE model without enough
     metadata); speed and energy are still valid.
4. If the user wants to improve it: `sweep_start(model)`, then poll `job_status` every
   ~60 seconds (tell the user it takes 5–15 minutes), then `job_result`.
   - If the result says the server queued parallel requests, ask the user before rerunning with
     `temp_server=True` (a separate temporary Ollama server is started and stopped).
     If models are loaded in their main server, ask again before passing `unload_main=True`.
5. Finish with a before/after summary: speed, J/token, g CO₂ per 1M tokens, and the
   `recommendations`. Quote numbers from the tools; never invent or round them into new claims.

## Rules

- Never run `ollama pull` or download models. When tokenwatt suggests a quantization tag,
  tell the user the tag and size and let them decide.
- Never change GPU power limits, clocks, or Ollama server settings. Give the command and let the
  user run it.
- CO₂ uses `TOKENWATT_GRID_G_PER_KWH` (default 475 g/kWh); mention the factor when quoting CO₂.
- The CLI has the same features: `tokenwatt info | models | bench MODEL | sweep MODEL | history`.
