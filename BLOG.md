# What does a local LLM answer cost in energy?

*Semih Karaismailoglu*

More and more people run LLMs on their own computers, but few of them know what the energy cost is. As an electrical engineering student, I wanted to show the cost of these systems. I measured GPU energy per token on a laptop with an RTX 5080, using Qwen2.5 models from 3 billion to 14 billion parameters.

The biggest surprise was how much the settings mattered. Processing eight requests at the same time used 6 times less energy per token than processing one. And the laptop's lowest-power mode turned out to be the most expensive one.

In this post, I show how quantization, model size, power modes and concurrent requests affect the energy cost, and what I would change first.

## How I measured it

The setup was an ASUS ROG Zephyrus G16 with an RTX 5080 Laptop GPU (16 GB), running the models in Ollama on Windows. The laptop was always plugged in, and the display ran on the integrated GPU so that the RTX only did the LLM work.

My main metric is **joules per token (J/token)**: the energy the GPU uses, divided by the number of tokens the model generates. For most experiments I sent requests back to back, sampled the GPU's power about ten times per second, and added it up over time.

To give a sense of scale, the 7B model at 4-bit precision needs about 1.05 J per token. A 500-token answer costs roughly 525 J, which is what a 10 W LED bulb uses in under a minute. One answer is tiny. Millions of answers are not, and that is where a factor of two or six starts to matter.

## Smaller numbers, smaller bill

Quantization stores a model's weights with fewer bits. FP16 uses 16 bits per weight, Q8 about 8, and Q4 about 4 to 5.

| Model | Weights (GB) | J/token | Tokens/s |
|---|---|---|---|
| 3B Q4 | 1.9 | 0.50 | 169 |
| 3B Q8 | 3.3 | 0.73 | 117 |
| 3B FP16 | 6.2 | 1.23 | 69 |
| 7B Q4 | 4.7 | 1.06 | 81 |
| 7B Q8 | 8.1 | 1.53 | 57 |
| 14B Q4 | 9.0 | 2.02 | 43 |

For the 3B model, Q4 used 2.4 times less energy per token than FP16. A quantized larger model can even beat a smaller one at full precision: 7B at Q4 costs less per token than 3B at FP16.

After my first five models, energy seemed to follow a simple line: more gigabytes, more joules. I used that line to predict the 14B model and got 1.74 J/token. The measured value was 2.02, which is 16% higher. File size explains most of the energy cost, but not all of it.

![Energy per token against model size](results/figures/exp2_j_vs_weights.png)

## Does Q4 give worse answers?

Cheap tokens are useless if the answers are wrong, so I gave five of the models 50 math word problems from the GSM8K test set.

The scores ranged from 45 to 47 correct out of 50. The Q4 version of the 3B model got 45 and the FP16 version got 47. With only 50 questions, a gap of two can easily be chance, so I can say that I found no clear quality loss, not that there is none.

Per *correct answer*, the 3B model used about 1.8 times less energy at Q4 than at FP16. This test also showed a weakness of J/token as a metric. Per token, the 3B Q4 model was 1.9 times cheaper than the 7B Q4 model. Per question, it was only 1.4 times cheaper, because the smaller model wrote longer answers.

## The low-power mode that costs more

My laptop has three power modes. I expected Silent to be the efficient one.

| Mode | GPU power | Tokens/s | J/token |
|---|---|---|---|
| Silent | 55 W | 38 | 1.44 |
| **Performance** | 86 W | 82 | **1.05** |
| Turbo | 110 W | 93 | 1.18 |

Silent cut the power by 36%, but it cut the speed by 53%. The GPU drew less power for much longer, so each token cost 37% more energy. Turbo was 14% faster than Performance and cost 12% more energy per token.

Low power and low energy are not the same thing. What counts is power multiplied by time.

![Energy per token in each power mode](results/figures/exp3_power_modes.png)

## Eight requests at once

This is the experiment closest to how a data center works. Servers rarely handle one request at a time; they process many together.

With one request, the 7B Q4 model used 1.04 J/token. With eight at once, it used 0.17. GPU power stayed almost the same, but total speed went from 86 to 508 tokens per second.

The path between one and eight was strange. Two requests saved almost nothing, and four saved only about 30%. My guess was that the empty slots were the problem: I had started Ollama with room for eight parallel requests, and most of that room was unused. To test this, I restarted it with four slots and sent the same four requests.

| Server slots | Requests | J/token | Total tokens/s |
|---|---|---|---|
| 8 | 4 | 0.71 | 124 |
| 4 | 4 | 0.30 | 299 |

One setting, `OLLAMA_NUM_PARALLEL`, made a 2.4 times difference. I did not investigate why this happens inside the engine, and I tested only one model and one Ollama version, so check it on your own setup.

![Energy per token against concurrent requests](results/figures/exp4_parallel.png)

## What went wrong

Several of my early numbers were wrong, and finding out why took as much care as the experiments.

- **Two seconds of nothing.** On Windows, my script connected to `localhost` and lost about 2 seconds per request before Ollama answered. The idle GPU power during that wait inflated my results by about 13%. Using `127.0.0.1` fixed it.
- **The screen turned off.** When the display went to sleep, the GPU was limited to about 33 W and energy per token rose about 4 times. I repeated those runs.
- **An impossible reading.** After a restart, the GPU's energy counter reported about 850 W on a chip limited to 130 W. I stopped relying on it and switched to sampled power under constant load.

If a number looks surprising, check the measurement before you explain it.

## Limits

I tested one laptop, one model family and one inference engine. I measured only the GPU, not the CPU, display or fans, so the energy at the wall socket is higher. The quality test was small. The ratios are more useful than the exact joules.

## What I would change first

If you run LLMs locally and care about energy:

1. **Batch your requests** if you have many, and set the number of parallel slots to what you really use.
2. **Start with Q4**, and check the quality on your own task.
3. **Do not assume that the quiet mode is the green mode.** Measure it.
4. **Pick the smallest model that gets the job done**, but compare energy per finished task, not only per token.

The code, raw data and figures are on GitHub: [SKara61/llm-energy-bench](https://github.com/SKara61/llm-energy-bench).
