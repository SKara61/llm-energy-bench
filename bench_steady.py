#!/usr/bin/env python3
"""
Steady-load energy benchmark: does not depend on the NVML energy counter.

Requests are sent back to back, so the GPU never goes idle. Under continuous
load NVML's sampled power is stable, and energy is its integral over time.
Each run covers the whole prompt set and gives one J/token value.

With several --modes the script pauses so the laptop power mode can be changed
by hand (for example in Armoury Crate).

Example:
    python bench_steady.py --model qwen2.5:7b --modes performance silent turbo
"""
import argparse
import csv
import os
import statistics
import sys
import threading
import time
from datetime import datetime

import pynvml
import requests

from bench import (OLLAMA_URL, GpuMonitor, check_power_source, keep_awake, load_prompts,
                   ollama_generate, ollama_models, ollama_show, ollama_unload)

FIELDS = ["timestamp", "mode", "power_source", "gpu", "model", "quant", "run",
          "requests", "output_tokens", "duration_s", "tok_per_s", "avg_power_w",
          "energy_j", "j_per_token", "counter_energy_j", "power_limit_w",
          "gpu_clock_mhz", "mem_clock_mhz", "temp_c", "power_samples"]


def nvml_or_blank(fn, *a, scale=1):
    try:
        return fn(*a) / scale
    except pynvml.NVMLError:
        return ""


class Sampler:
    """Timestamped power, clocks and temperature, recorded until stopped."""

    def __init__(self, mon, interval):
        self.h, self.power, self.interval = mon.handle, mon.power_w, interval
        self.rows, self._stop = [], threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                self.rows.append((
                    time.perf_counter(), self.power(),
                    pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_GRAPHICS),
                    pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_MEM),
                    pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU)))
            except pynvml.NVMLError:
                pass
            self._stop.wait(self.interval)

    def window(self, t0, t1):
        return [r for r in self.rows if t0 <= r[0] <= t1]

    def stop(self):
        self._stop.set()
        self.thread.join()


def gpu_share(model):
    """Fraction of the loaded model that is in VRAM, or None if unknown."""
    for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=10).json().get("models", []):
        if m.get("name") == model and m.get("size"):
            return m.get("size_vram", 0) / m["size"]
    return None


def time_weighted_power(rows):
    e = sum((a[1] + b[1]) / 2 * (b[0] - a[0]) for a, b in zip(rows, rows[1:]))
    return e / (rows[-1][0] - rows[0][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", required=True, help="labels, measured in order")
    ap.add_argument("--no-prompt", action="store_true",
                    help="do not wait for Enter (use with a single mode)")
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=60, help="seconds of load before measuring")
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="results/steady.csv")
    args = ap.parse_args()
    if args.no_prompt and len(args.modes) > 1:
        ap.error("--no-prompt works with a single mode only")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    keep_awake()
    mon = GpuMonitor(args.gpu, args.interval)
    try:
        missing = [m for m in args.model if m not in ollama_models()]
        if missing:
            sys.exit(f"Model(s) not pulled: {missing}. Run: ollama pull <model>")
    except requests.RequestException as e:
        sys.exit(f"Cannot reach Ollama. Is it running? ({e})")
    prompts = load_prompts(args.prompts, args.limit)
    summary = []

    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()

        prompted = None
        for mode, model in [(a, b) for a in args.modes for b in args.model]:
            if mode != prompted and not args.no_prompt:
                print("\a")
                input(f"=== Switch the laptop to {mode.upper()} mode, then press Enter ===")
            prompted = mode
            for other in args.model:
                if other != model:
                    ollama_unload(other)
            quant, _ = ollama_show(model)
            print(f"\n=== {model} ({quant}), {mode} ===")
            source = check_power_source()
            print(f"  warming up under load for {args.warmup:.0f} s...")
            t_end = time.perf_counter() + args.warmup
            ollama_generate(model, "Say hello.", 16, seed=0)
            share = gpu_share(model)
            if share is not None and share < 0.999:
                print(f"  SKIPPED: only {share:.0%} of the model fits in VRAM")
                ollama_unload(model)
                continue
            i = 0
            while time.perf_counter() < t_end:
                ollama_generate(model, prompts[i % len(prompts)]["prompt"],
                                args.num_predict, seed=0)
                i += 1

            sampler = Sampler(mon, args.interval)
            values = []
            for run in range(1, args.runs + 1):
                c0 = mon._energy_mj() if mon.has_energy_counter else None
                t0, tokens = time.perf_counter(), 0
                for p in prompts:
                    res = ollama_generate(model, p["prompt"], args.num_predict, seed=run)
                    tokens += res.get("eval_count", 0) or 0
                t1 = time.perf_counter()
                counter = (mon._energy_mj() - c0) / 1000 if c0 is not None else ""
                rows = sampler.window(t0, t1)
                if len(rows) < 2 or not tokens:
                    sys.exit("No power samples or tokens recorded; stopping.")
                dur, power = t1 - t0, time_weighted_power(rows)
                jpt = power * dur / tokens
                limit = nvml_or_blank(pynvml.nvmlDeviceGetEnforcedPowerLimit, mon.handle,
                                      scale=1000)
                w.writerow({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "mode": mode, "power_source": source, "gpu": mon.name,
                    "model": model, "quant": quant, "run": run,
                    "requests": len(prompts), "output_tokens": tokens,
                    "duration_s": round(dur, 3), "tok_per_s": round(tokens / dur, 2),
                    "avg_power_w": round(power, 2), "energy_j": round(power * dur, 2),
                    "j_per_token": round(jpt, 4),
                    "counter_energy_j": round(counter, 2) if counter != "" else "",
                    "power_limit_w": limit,
                    "gpu_clock_mhz": round(statistics.median(r[2] for r in rows)),
                    "mem_clock_mhz": round(statistics.median(r[3] for r in rows)),
                    "temp_c": max(r[4] for r in rows), "power_samples": len(rows)})
                f.flush()
                values.append((jpt, tokens / dur, power))
                print(f"  {mode} run {run}/{args.runs} | {power:5.1f} W | "
                      f"{tokens / dur:6.1f} tok/s | {jpt:.3f} J/tok | "
                      f"{round(statistics.median(r[2] for r in rows))} MHz | "
                      f"{max(r[4] for r in rows)} C")
            sampler.stop()
            summary.append((mode, model, *(statistics.median(v[k] for v in values) for k in range(3))))

            ollama_unload(model)

    print("\nMedians:")
    for mode, model, jpt, tps, pw in summary:
        print(f"  >> {mode:<12} {model:<28} {jpt:.3f} J/token | {tps:.1f} tok/s | {pw:.1f} W")
    print(f"\nSaved: {args.out}\a")
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
