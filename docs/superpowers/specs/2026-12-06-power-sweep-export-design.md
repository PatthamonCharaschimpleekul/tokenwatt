# tokenwatt v0.2 — power sweep, export, and a preprint

Date: 2026-12-06. Owner approved: "ทำต่อได้เลย ทำเรื่อยให้พร้อมส่ง และตรวจสอบการพิมพ์".

## Why

v0.1 found that on the owner's laptop (RTX 5070 Ti Laptop, 55 W cap), decode is limited by the
power cap, not by memory bandwidth. A 2026 H200 study found the opposite (power caps barely
matter in datacenter decode). To make this a publishable result we need:

1. Speed and J/token **across power limits**. That tells us whether speed tracks the limit,
   i.e. whether decode turns compute-starved under a cap.
2. Data from **more machines**. For that, an anonymised export that users can share.
3. A **preprint** (arXiv, free) built from those data, proofread.

## Power sweep

- `tokenwatt power-sweep MODEL [--limits 30,45,55,65,90,115,140] [--apply] [--label NAME]
  [--concurrency 1,4] [--temp-server] [--unload-main]`
- Without `--apply`: measures at the current limit only and tags rows with the enforced
  limit and the optional `--label` (e.g. the laptop's performance mode). Users can rerun under
  other modes. Nothing is changed.
- With `--apply`: needs admin/root. For each limit: `nvidia-smi -pl <W>`, wait 3 s to settle,
  then bench. The original limit is **always restored** (finally block, also on Ctrl-C/error).
  Limits outside NVML's [min, max] are refused. If setting fails (no admin, laptop not
  supported), it stops with a clear message and still restores.
- `--apply` is CLI-only. The MCP server exposes power sweep **without** apply, because changing
  power is a system setting the user runs themselves.
- Rows record: enforced limit (read from NVML during the run), avg power, SM and mem clocks,
  power-capped fraction, J/token, tok/s.

## Export

- `tokenwatt export FILE` (CLI) and `export(path)` (MCP): writes JSON with a whitelist of
  fields only: GPU name, driver version, OS name, model, quant, options, metrics, roofline
  numbers, date (no time). No hostnames, server URLs, user paths, or loaded-model lists.
- Users share the file by hand (e.g. attach to a GitHub issue). tokenwatt never uploads.

## Preprint

- `paper/` with LaTeX (`main.tex`, `refs.bib`) and `paper/make_figures.py`. The script builds
  figures and tables from export JSON in `paper/data/`, so new data means one rerun.
- Title direction: decode on power-capped consumer GPUs. Claims only what the data show.
  Related work is cited from papers actually read.
- Proofread: codespell over the repo, plus a manual read of the paper and README.

## Calls made by Claude

- Default limits list: 30,45,55,65,90,115,140 W (spans the card's 5–140 W range sensibly).
- Concurrency default for power sweep: 1 and 4 (single-user vs batched).
- `matplotlib` goes in a `paper` dependency group, not in the runtime deps.
