# LLM Inference Energy Benchmark

How many joules does a local LLM spend per generated token, and how much can
quantization, model size and GPU power modes reduce it?

This project measures **GPU energy per token (J/token)**, throughput and
power draw for open LLMs served with [Ollama](https://ollama.com), on a
consumer laptop GPU (RTX 5080 Laptop).

## Method

- GPU energy is read from NVIDIA's hardware energy counter via NVML
  (`nvmlDeviceGetTotalEnergyConsumption`). If the counter is unavailable,
  power is sampled every 100 ms and integrated (trapezoid rule).
- Idle power with the model loaded is measured first, so results are reported
  both as **total** and **dynamic** (total minus idle) energy.
- Generation is deterministic (`temperature=0`, fixed seed) with a fixed
  output cap (`num_predict`, default 256 tokens).
- 20 fixed prompts in 5 categories (QA, reasoning, code, summarization,
  creative), each repeated several times.

## Methodology notes

- **Use `127.0.0.1`, not `localhost`.** On Windows, `localhost` resolves to IPv6
  first; Ollama listens on IPv4 only, so each request waited ~2 s before
  falling back. That idle time was counted as inference energy and inflated
  J/token by ~13% in pilot runs.
- **GPU mode matters.** In dGPU-only ("Ultimate") mode the display also runs on
  the RTX GPU: idle power was ~32 W vs ~16 W in hybrid ("Optimized") mode, and
  J/token was ~36% higher in a small pilot (`results/pilot_ultimate_vs_optimized.csv`).
  All experiments use hybrid mode.

## Setup (Windows)

1. Install [Ollama](https://ollama.com/download) and pull models, e.g.:
   ```
   ollama pull qwen2.5:7b
   ollama pull qwen2.5:7b-instruct-q8_0
   ollama pull qwen2.5:7b-instruct-fp16
   ```
2. Install Python deps:
   ```
   pip install -r requirements.txt
   ```
3. **Plug in the charger** and close other GPU apps (games, browsers with video).

## Run

```
python bench.py --model qwen2.5:7b --runs 3 --tag turbo-plugged
```

Quick test with 3 prompts and 1 run:

```
python bench.py --model qwen2.5:7b --limit 3 --runs 1 --idle-seconds 5
```

Outputs:
- `results/raw.csv` - one row per request (energy, J/token, tok/s, power, temperature)
- `results/raw.responses.jsonl` - model outputs, for quality checks

## Experiments

| # | Question | Variable |
|---|----------|----------|
| 1 | How much energy does quantization save, and at what quality cost? | FP16 / Q8 / Q4 |
| 2 | Is a smaller model "good enough" per joule? | 1-3B / 7-8B / 14B |
| 3 | Is there an efficiency sweet spot below max power? | Silent / Performance / Turbo |
| 4 | How does batching change J/token? | 1 / 2 / 4 / 8 concurrent requests |

## Status

- [x] Measurement script
- [ ] Experiment 1-4
- [ ] Plots
- [ ] Write-up
