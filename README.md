# LLM Inference Energy Benchmark

How many joules does a local LLM spend per generated token, and how much can
quantization, model size and GPU power modes reduce it?

This project measures **GPU energy per token (J/token)**, throughput and
power draw for open LLMs served with [Ollama](https://ollama.com), on a
consumer laptop GPU (RTX 5080 Laptop).

**Read the full story: [What does a local LLM answer cost in energy?](BLOG.md)**

## Key results

| Change | Energy per token |
|---|---|
| 8 concurrent requests instead of 1 (7B Q4) | 6x less |
| Q4 instead of FP16 (3B) | 2.4x less |
| 4 server slots instead of 8, for the same 4 requests | 2.4x less |
| "Silent" power mode instead of "Performance" | 37% **more** |

One laptop, one model family, GPU energy only. Details and caveats are below.

## Method

- Experiments 2-4 (`bench_steady.py`, `bench_parallel.py`): the GPU is kept under
  continuous load, power is sampled every 100 ms via NVML and integrated over time.
- Experiments 1 and 1b (`bench.py`): energy is read per request from NVIDIA's hardware
  counter (`nvmlDeviceGetTotalEnergyConsumption`), which proved unreliable at times.
  See the methodology notes.
- In Experiment 1, idle power with the model loaded is measured first, so results are
  reported both as **total** and **dynamic** (total minus idle) energy.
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

> These values come from the NVML energy counter. Experiment 2 repeats all five
> models with a more robust method: three agree within 2%, while 3B-Q8 and 3B-FP16
> read 6-9% too high here. Prefer the Experiment 2 numbers.

**Key findings**

1. **Q4 uses 2.6x less energy per token than FP16** on the 3B model
   (0.51 vs 1.32 J/token) and generates 2.5x faster.
2. **Energy per token grows with model size in bytes.** The near-perfect linear fit
   in the figure below (R^2 = 0.99) did not hold up when a 14B model was added; see
   Experiment 2.
3. **A bigger quantized model can be cheaper than a smaller full-precision
   one:** 7B-Q4 (1.07 J/token) costs less than 3B-FP16 (1.32 J/token).
   See Experiment 1b for output quality.

![J/token vs weight size](results/figures/exp1_j_vs_weights.png)

**Unplanned finding: screen-off throttling.** When the laptop display turned
off mid-run, the GPU was capped at ~33 W, generation slowed ~11x and energy per
token rose ~4x. These 41 requests are excluded from the table above (the two
affected models were re-measured with the display kept on) and kept in
`results/exp1_quant.csv` for reference.

![Screen-off throttling](results/figures/exp1_screen_off_throttle.png)

## Results: Experiment 1b (energy per correct answer)

50 GSM8K math questions, one run per model (`temperature=0`), up to 512 output
tokens. Reproduce with `python score_quality.py`.

![Energy per correct answer](results/figures/exp1b_energy_per_correct.png)

| Model | Quant | Correct | J/question | J/correct answer | J/correct, offset removed |
|---|---|---|---|---|---|
| 3B | Q4 | 45/50 | 187 | 208 | 177 |
| 3B | Q8 | 45/50 | 218 | 242 | 224 |
| 3B | FP16 | 47/50 | 362 | 385 | 363 |
| 7B | Q4 | 46/50 | 263 | 286 | 277 |
| 7B | Q8 | 47/50 | 349 | 371 | 353 |

- **3B-Q4 is the cheapest per correct answer**, 1.8x less energy than 3B-FP16.
- **No clear quality loss from quantization was detected.** The models differ by at
  most 2 of 50 questions, which is within chance. A larger sample is needed to
  measure small differences.
- **The 3B-Q4 vs 7B-Q4 gap shrinks from 1.9x per token to 1.4x per question**,
  because the 3B model writes longer answers (294 vs 221 tokens on average).
- **Energy caveat.** In this session the counter added about 8-28 J to every request,
  an offset that was near zero for most models in Experiment 1. The last column removes it
  with a per-model linear fit (energy vs duration). The ranking is the same either way.

## Results: Experiment 2 (model size)

Six models with the steady-load method (`bench_steady.py`), Performance mode,
3 runs of 20 prompts each. Reproduce with `python analyze_size.py`.

![J/token vs weights, six models](results/figures/exp2_j_vs_weights.png)

| Model | Quant | Weights (GB) | J/token | tok/s | J/token per GB |
|---|---|---|---|---|---|
| 3B | Q4 | 1.9 | 0.504 | 169 | 0.27 |
| 3B | Q8 | 3.3 | 0.732 | 117 | 0.22 |
| 3B | FP16 | 6.2 | 1.234 | 69 | 0.20 |
| 7B | Q4 | 4.7 | 1.056 | 81 | 0.23 |
| 7B | Q8 | 8.1 | 1.526 | 57 | 0.19 |
| 14B | Q4 | 9.0 | 2.021 | 43 | 0.23 |

- **A prediction that failed.** The Experiment 1 fit predicted 1.74 J/token for 14B-Q4.
  The measured value is 2.02, 16% higher.
- **Bytes explain most of the energy, not all of it** (R^2 = 0.96 over six models).
  Within each model size, Q4 costs more energy *per gigabyte* than Q8 or FP16. A plausible
  reason is that Q4 packs more parameters, and so more arithmetic, into each byte.
  This explanation was formed after seeing the data and is not tested separately.
- **Power is about the same for every model (85-86 W)**, so in this mode energy per
  token is essentially set by speed.
- With this method Q4 uses **2.4x** less energy per token than FP16 on the 3B model.

## Results: Experiment 3 (laptop power modes)

Qwen2.5 7B Q4, 5 runs of 20 prompts per ASUS power mode, requests sent back to
back after 60 s of warm-up. Energy is sampled power integrated over time
(`bench_steady.py`). Reproduce with `python analyze_power.py`.

![Power modes](results/figures/exp3_power_modes.png)

| Mode | J/token | tok/s | GPU power (W) | GPU clock (MHz) | Memory clock (MHz) |
|---|---|---|---|---|---|
| Silent | 1.435 | 38 | 55 | 375 | 9001 |
| **Performance** | **1.051** | 82 | 86 | 1260 | 9001 |
| Turbo | 1.180 | 93 | 110 | 1515 | 11101 |

- **The lowest-power mode uses the most energy.** Silent cuts power by 36% but
  speed by 53%, so each token costs 37% more energy than in Performance mode.
- **Turbo is 14% faster but costs 12% more energy per token.**
- **Performance mode is the most efficient of the three.** The true optimum may lie
  between these presets; only three points were measured.
- Silent keeps the same memory clock as Performance but drops the GPU clock to
  375 MHz and runs at half the speed. So speed is not set by memory bandwidth alone.
- Scope: GPU energy only. CPU, display and fans are not included.

## Results: Experiment 4 (concurrent requests)

Qwen2.5 7B Q4, Performance mode, Ollama 0.40.26, 1024-token context per request.
N requests are kept open at all times (`bench_parallel.py`). "Slots" is the server
setting `OLLAMA_NUM_PARALLEL`. Reproduce with `python analyze_parallel.py`.

![Energy vs concurrency](results/figures/exp4_parallel.png)

| Server slots | Concurrent requests | J/token | Total tok/s | tok/s per request |
|---|---|---|---|---|
| 8 | 1 | 1.041 | 86 | 86 |
| 8 | 2 | 0.994 | 89 | 45 |
| 8 | 4 | 0.712 | 124 | 31 |
| 8 | 6 | 0.438 | 201 | 33 |
| 8 | 7 | 0.335 | 262 | 37 |
| **8** | **8** | **0.172** | **508** | **64** |
| 4 | 3 | 0.519 | 170 | 57 |
| **4** | **4** | **0.296** | **299** | **75** |

- **Eight concurrent requests use 6x less energy per token than one** (0.17 vs 1.04 J).
  GPU power stays at 87-89 W; the gain comes from doing more work in the same time.
- **Empty slots are expensive.** The same 4 requests cost 0.71 J/token on an 8-slot
  server and 0.30 on a 4-slot server, 2.4x less, from one configuration setting.
- **Practical rule for this setup:** set `OLLAMA_NUM_PARALLEL` to the number of requests
  you really expect, not to a generous maximum.
- The slot effect was predicted before the 4-slot run and confirmed by it. The cause inside
  the inference engine was not investigated. A possible one is that a partly filled
  batch is split into several GPU passes.
- Scope: one model, one Ollama version, short prompts. Other engines may behave differently.

## Methodology notes

- **Use `127.0.0.1`, not `localhost`.** On Windows, `localhost` resolves to IPv6
  first; Ollama listens on IPv4 only, so each request waited ~2 s before
  falling back. That idle time was counted as inference energy and inflated
  J/token by ~13% in pilot runs.
- **The energy counter can be wrong.** In one session after a reboot, the NVML counter
  reported up to ~850 W on a GPU limited to 130 W, and the error faded slowly over
  minutes (`results/exp1b_gsm8k.csv`, energy columns not usable). `bench.py` now
  compares the counter with sampled power under steady load, and only starts
  measuring once they agree within 5%. `bench_steady.py` avoids the counter
  entirely; it is the preferred method for all new results.
- **GPU mode: not established yet.** All experiments use hybrid mode ("Optimized").
  An early pilot suggested higher J/token in dGPU-only ("Ultimate") mode, but its
  energy values show a similar fading pattern, so it needs to be repeated.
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
| 1 | How much energy does quantization save? | FP16 / Q8 / Q4 |
| 1b | What does it cost in quality? Energy per *correct* answer | GSM8K, 50 questions |
| 2 | Is a smaller model "good enough" per joule? | 1-3B / 7-8B / 14B |
| 3 | Is there an efficiency sweet spot below max power? | Silent / Performance / Turbo |
| 4 | How does batching change J/token? | 1 / 2 / 4 / 8 concurrent requests |

## Data

`prompts_gsm8k.jsonl` is a fixed random sample (seed 42) of 50 questions from the
GSM8K test set (Cobbe et al., 2021, *Training Verifiers to Solve Math Word
Problems*), MIT license: https://github.com/openai/grade-school-math

One reference answer was corrected: `gsm_1309` is listed as 2280 in GSM8K, but
750 + 430 + 700 + 300 = 2180.

## Status

- [x] Measurement script
- [x] Experiment 1 (quantization) + plots
- [x] Experiment 1b (accuracy and energy per correct answer, 50 questions)
- [x] Experiment 3 (power modes)
- [x] Experiment 2 (model size)
- [x] Experiment 4 (concurrent requests)
- [x] Write-up ([BLOG.md](BLOG.md))
