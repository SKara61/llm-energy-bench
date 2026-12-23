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

## Results: Experiment 1 (quantization)

Qwen2.5 3B and 7B, Ollama, RTX 5080 Laptop GPU, hybrid GPU mode, ASUS
"Performance" mode, AC power. 20 prompts x 3 runs = 60 requests per model,
up to 256 output tokens each. Reproduce the figures with `python analyze.py`.

![J/token per configuration](results/figures/exp1_j_per_token.png)

| Model | Quant | Weights (GB) | J/token | Dynamic J/token | tok/s | Avg power (W) |
|---|---|---|---|---|---|---|
| 3B | Q4 | 1.9 | 0.511 | 0.428 | 174 | 58 |
| 3B | Q8 | 3.3 | 0.800 | 0.687 | 120 | 68 |
| 3B | FP16 | 6.2 | 1.317 | 1.106 | 69 | 77 |
| 7B | Q4 | 4.7 | 1.073 | 0.911 | 85 | 75 |
| 7B | Q8 | 8.1 | 1.539 | 1.296 | 58 | 79 |

**Key findings**

1. **Q4 uses 2.6x less energy per token than FP16** on the 3B model
   (0.51 vs 1.32 J/token) and generates 2.5x faster.
2. **Energy per token is almost linear in model size in bytes**
   (J/token = 0.167 x GB + 0.24, R^2 = 0.99). Token generation is
   memory-bandwidth bound: every token reads all the weights once, so fewer
   bytes means fewer joules.
3. **A bigger quantized model can be cheaper than a smaller full-precision
   one:** 7B-Q4 (1.07 J/token) costs less than 3B-FP16 (1.32 J/token).
   Output quality is not measured yet (next step).

![J/token vs weight size](results/figures/exp1_j_vs_weights.png)

**Unplanned finding: screen-off throttling.** When the laptop display turned
off mid-run, the GPU was capped at ~33 W, generation slowed ~11x and energy per
token rose ~4x. These 41 requests are excluded from the table above (the two
affected models were re-measured with the display kept on) and kept in
`results/exp1_quant.csv` for reference.

![Screen-off throttling](results/figures/exp1_screen_off_throttle.png)

## Methodology notes

- **Use `127.0.0.1`, not `localhost`.** On Windows, `localhost` resolves to IPv6
  first; Ollama listens on IPv4 only, so each request waited ~2 s before
  falling back. That idle time was counted as inference energy and inflated
  J/token by ~13% in pilot runs.
- **GPU mode matters.** In dGPU-only ("Ultimate") mode the display also runs on
  the RTX GPU: idle power was ~32 W vs ~16 W in hybrid ("Optimized") mode, and
  J/token was ~36% higher in a small pilot (`results/pilot_ultimate_vs_optimized.csv`).
  All experiments use hybrid mode.
- **Keep the display on.** With the screen off, the laptop's power policy caps
  the GPU at ~33 W. Run `powercfg /change monitor-timeout-ac 0` before long runs.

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
- [x] Experiment 1 (quantization) + plots
- [ ] Quality check of outputs per quantization level
- [ ] Experiments 2-4
- [ ] Write-up
