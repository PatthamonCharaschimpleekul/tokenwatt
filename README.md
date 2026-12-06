# tokenwatt ⚡

**Is your local LLM limited by memory bandwidth, by power, or by something you can fix? And how many joules does each token cost?**

tokenwatt is a [Claude Code](https://claude.com/claude-code) plugin (skill + MCP server) and a plain CLI. It runs your [Ollama](https://ollama.com) models on your NVIDIA GPU and gives you a roofline verdict with real energy numbers:

- **Speed:** decode and prefill tokens/s, plus total tokens/s across parallel streams.
- **Roofline:** bytes read per token, effective GB/s, and % of your GPU's peak memory bandwidth.
- **Diagnosis:** `cpu_offload`, `power_capped`, `memory_bound_near_peak`, `memory_bound` or `underutilized`, with the reason.
- **Energy:** joules per token from the GPU's own energy counter, plus **g CO₂ per 1M tokens**.
- **Sweep:** tries context sizes, quantizations you've already pulled, and 1/2/4 parallel streams, then ranks them.

It never downloads models, never restarts your Ollama, and never changes GPU power or clock settings unless you explicitly run `power-sweep --apply`. It measures and tells you what to try.

## Why

Making one new token means reading every weight (plus the KV cache) from VRAM, while the compute units mostly wait. So decode speed ≈ memory bandwidth ÷ bytes per token, and the levers are *fewer bytes* (quantization, smaller KV cache) or *more tokens per byte read* (parallel streams). Energy follows the same logic: idle compute still draws power, so serving several streams at once lowers the joules per token.

Most tools only show tokens/s. tokenwatt shows where that number sits against the hardware limit and what it costs in energy.

## Example (RTX 5070 Ti Laptop, qwen3:8b Q4_K_M)

`uv run tokenwatt sweep qwen3:8b --temp-server`, real output:

| variant | streams | decode tok/s | total tok/s | eff. GB/s | % of peak | avg W | J/token | g CO₂ / 1M tok | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 1 | 46.5 | 45.8 | 244 | 36 | 52.4 | 1.223 | 161 | cpu_offload |
| num_ctx=4096 | 1 | 42.9 | 42.3 | 225 | 33 | 52.2 | 1.325 | 175 | power_capped |
| num_ctx=8192 | 1 | 46.4 | 45.7 | 243 | 36 | 52.1 | 1.225 | 162 | power_capped |
| streams=2 (queued by server) | 2 | 51.1 | 50.5 | 133 | 20 | 53.4 | 1.115 | 147 | power_capped |
| streams=1 (temp server) | 1 | 41.8 | 41.2 | 219 | 33 | 52.4 | 1.346 | 178 | power_capped |
| streams=2 (temp server) | 2 | 51.4 | 100.3 | 264 | 39 | 49.4 | 0.571 | 75 | power_capped |
| **streams=4 (temp server)** | 4 | 47.4 | **167.6** | 222 | 33 | **40.0** | **0.291** | **38** | power_capped |

What it found on this laptop:

1. **Ollama's default context (40,960 tokens) pushes 11% of the model to the CPU** (`cpu_offload`). `num_ctx` 4096 or 8192 brings it fully onto the GPU, but here that alone didn't add speed, because:
2. **The GPU is power-capped at 55 W** (it accepts up to 140 W). The driver drops compute clocks to roughly 400–1200 MHz (max 3090), and on average the memory clock drops too (9.0–13.3 GHz of 14.0), so only about a third of the 672 GB/s is used. tokenwatt reports this as `power_capped` and suggests the laptop's performance mode.
3. **The user's Ollama queued parallel requests**, so tokenwatt started a temporary server with `OLLAMA_NUM_PARALLEL=4`. There, **4 streams gave 3.7× the total tokens/s at 76% less energy per token** (1.223 → 0.291 J). Average power even fell from 52 W to 40 W. Each weight read now serves four tokens instead of one.

## Install

**Needs:** an NVIDIA GPU and driver, [Ollama](https://ollama.com), and [uv](https://docs.astral.sh/uv/). PyTorch and CUDA toolkit are not needed.

### As a Claude Code plugin

```
/plugin marketplace add PatthamonCharaschimpleekul/tokenwatt
/plugin install tokenwatt@tokenwatt
```

The first start installs tokenwatt's two Python dependencies with uv, which takes a few seconds. Running `uv sync` once in the plugin folder avoids an MCP start timeout. Then ask: *"why is my qwen3:8b slow?"* or *"how much energy does gemma3 use per token?"*

### As a CLI

```
git clone https://github.com/PatthamonCharaschimpleekul/tokenwatt
cd tokenwatt
uv run tokenwatt info                 # GPU, peak bandwidth, power limit
uv run tokenwatt models               # pulled Ollama models
uv run tokenwatt bench qwen3:8b       # one model, ~1 minute
uv run tokenwatt bench qwen3:8b --num-ctx 4096
uv run tokenwatt sweep qwen3:8b       # 5-15 minutes
uv run tokenwatt sweep qwen3:8b --temp-server   # if your server queues parallel requests
uv run tokenwatt power-sweep qwen3:8b            # observe-only: rows at the current limit
uv run tokenwatt export results.json             # anonymised results to share
uv run tokenwatt history
```

**Power-limit sweep (opt-in, needs admin/root):** `uv run tokenwatt power-sweep qwen3:8b --apply --temp-server` sets each limit with `nvidia-smi -pl` (default 30-140 W; limits outside what your GPU allows are skipped), measures 1 and 4 streams, and always restores your original limit afterwards, even on errors or Ctrl+C. Many laptops don't expose the software limit (`nvidia-smi` shows `power.limit [N/A]` because the firmware sets the cap). There tokenwatt refuses to change it, since it couldn't restore it; compare the laptop's power modes with `power-sweep --label <mode>` instead.

### Any MCP client

```json
{ "mcpServers": { "tokenwatt": { "command": "uv", "args": ["run", "--directory", "/path/to/tokenwatt", "tokenwatt-mcp"] } } }
```

MCP tools: `gpu_info`, `list_models`, `bench`, `sweep_start`, `power_sweep_start` (observe-only), `export`, `job_status`, `job_result`, `job_cancel`, `recommend`, `history`.

## How the numbers are made

| number | how |
|---|---|
| peak bandwidth | NVML max memory clock × 2 × bus width ÷ 8 (override: `TOKENWATT_PEAK_GBPS`) |
| bytes per token | model file size + KV bytes/token × mean context (KV from the model's layer count, KV heads and head dims) |
| effective GB/s | bytes per token × decode steps/s (parallel streams share one weight read) |
| energy | NVML total-energy counter, start to end of each run; falls back to integrating sampled power |
| idle power | 2 s of measurement before the runs; `joules_per_token_above_idle` subtracts it |
| `power_capped` | NVML says the clocks were lowered for the power limit in ≥50% of samples |
| CO₂ | kWh × `TOKENWATT_GRID_G_PER_KWH` (default 475 g/kWh, a rough world average; set your own grid's factor) |
| runs | 1 warm-up (not counted) + 3 runs for `bench` (2 per row in `sweep`), temperature 0, seed 42, median reported |

Results are saved to `~/.tokenwatt/history.jsonl` (override with `TOKENWATT_HOME`).

**Limits:** the file size slightly overstates the bytes read (only one row of the embedding table is read per token). For mixture-of-experts models (e.g. qwen3-coder, gpt-oss) the bytes read per token are *estimated* from the expert counts. KV size assumes an f16 cache and full attention, so it overstates KV for `OLLAMA_KV_CACHE_TYPE=q8_0` and sliding-window models. Only NVIDIA GPUs and Ollama are supported for now. GPU energy only: CPU and RAM power aren't counted.

## Safety

- No model downloads. When a quantization comparison would help, tokenwatt names the tag and size, and you decide whether to pull it.
- `--temp-server` starts a **separate** `ollama serve` on a free port with `OLLAMA_NUM_PARALLEL` set, and always stops it afterwards. Your own server isn't touched. If your server has models loaded (they'd share VRAM), it stops and asks for `--unload-main`.
- Models that tokenwatt loads are unloaded at the end. Your own loaded models stay.
- Power-limit and server settings are only suggested, never applied, except `power-sweep --apply`, which you run yourself from the CLI and which restores the original limit. The MCP server never changes power limits.

## ภาษาไทย

tokenwatt เป็นปลั๊กอินของ Claude Code (มีทั้ง skill และ MCP server) และใช้เป็น CLI ธรรมดาได้ด้วย ใช้วัดว่า LLM ที่รันบนเครื่องผ่าน Ollama ติดคอขวดตรงไหน มีได้สามแบบ:

- **bandwidth หน่วยความจำ:** ทุก token ต้องอ่าน weight ทั้งหมดจาก VRAM ใหม่หนึ่งรอบ
- **เพดานไฟ:** พบบ่อยในโน้ตบุ๊ก
- **โมเดลล้นจาก VRAM ไปอยู่ใน RAM:** มักเกิดจากตั้ง context ยาวเกินไป

นอกจากนี้ยังบอกด้วยว่าแต่ละ token ใช้พลังงานกี่จูล และปล่อย CO₂ กี่กรัมต่อ 1 ล้าน token

**ติดตั้งใน Claude Code:** พิมพ์ `/plugin marketplace add PatthamonCharaschimpleekul/tokenwatt` แล้วตามด้วย `/plugin install tokenwatt@tokenwatt` จากนั้นถาม Claude ได้เลย เช่น "ทำไม qwen3:8b ช้า" หรือ "gemma3 ใช้ไฟต่อ token เท่าไหร่"

**ใช้เป็น CLI:** `uv run tokenwatt bench qwen3:8b`

ค่า CO₂ ตั้งได้ด้วยตัวแปร `TOKENWATT_GRID_G_PER_KWH` เช่น ใส่ค่าการปล่อยคาร์บอนของไฟฟ้าไทย ค่าเริ่มต้นคือ 475 ซึ่งเป็นค่าเฉลี่ยโลกคร่าวๆ

tokenwatt ไม่โหลดโมเดลเอง ไม่รีสตาร์ท Ollama และไม่เปลี่ยนค่าไฟหรือสัญญาณนาฬิกาของ GPU ทำแค่วัดผลแล้วแนะนำ

## License

MIT
