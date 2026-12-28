#!/usr/bin/env python3
"""
Concurrent-request energy benchmark (steady load, sampled power).

N workers each keep one request open at all times. After a warm-up, tokens and
power are measured over fixed time windows. Tokens are assigned to a window by
the arrival time of the streamed chunks.

The Ollama server must allow enough parallel requests:
    $env:OLLAMA_NUM_PARALLEL=8; ollama serve

Example:
    python bench_parallel.py --model qwen2.5:7b --levels 1 2 4 8 --mode performance
"""
import argparse
import csv
import json
import os
import statistics
import sys
import threading
import time
from datetime import datetime

import pynvml
import requests

from bench import (OLLAMA_URL, GpuMonitor, check_power_source, keep_awake,
                   load_prompts, ollama_models, ollama_show, ollama_unload)
from bench_steady import Sampler, gpu_share, time_weighted_power

FIELDS = ["timestamp", "mode", "power_source", "gpu", "model", "quant", "concurrency",
          "window", "duration_s", "active_streams", "tokens", "tok_per_s",
          "tok_per_s_per_stream", "avg_power_w", "energy_j", "j_per_token",
          "gpu_clock_mhz", "mem_clock_mhz", "temp_c"]


class Load:
    """N closed-loop workers. finished: (chunk arrival times, eval_count)."""

    def __init__(self, model, prompts, n, num_predict, num_ctx):
        self.model, self.prompts = model, prompts
        self.options = {"num_predict": num_predict, "num_ctx": num_ctx, "temperature": 0}
        self.finished, self.errors = [], []
        self._next, self._lock, self._stop = 0, threading.Lock(), threading.Event()
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(n)]
        for t in self.threads:
            t.start()

    def _work(self):
        session = requests.Session()
        while not self._stop.is_set():
            with self._lock:
                i = self._next
                self._next += 1
            try:
                times, count = [], 0
                with session.post(f"{OLLAMA_URL}/api/generate", stream=True, timeout=900, json={
                        "model": self.model, "prompt": self.prompts[i % len(self.prompts)]["prompt"],
                        "stream": True, "keep_alive": "15m",
                        "options": {**self.options, "seed": i}}) as r:
                    r.raise_for_status()
                    for line in r.iter_lines(chunk_size=1):
                        if not line:
                            continue
                        d = json.loads(line)
                        if d.get("error"):
                            raise RuntimeError(d["error"])
                        if d.get("done"):
                            count = d.get("eval_count", 0) or 0
                        else:
                            times.append(time.perf_counter())
                if times:
                    with self._lock:
                        self.finished.append((times, count))
            except (requests.RequestException, RuntimeError, ValueError) as e:
                self.errors.append(e)
                self._stop.set()

    def stop(self):
        self._stop.set()
        for t in self.threads:
            t.join()


def window_stats(finished, t0, t1):
    tokens = active = 0.0
    for times, count in finished:
        inside = sum(t0 <= t < t1 for t in times)
        tokens += count * inside / len(times)
        active += max(0.0, min(times[-1], t1) - max(times[0], t0))
    return tokens, active / (t1 - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--mode", default="performance", help="power mode label to record")
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--window-seconds", type=float, default=60)
    ap.add_argument("--warmup", type=float, default=60)
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--num-ctx", type=int, default=1024, help="context per request")
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="results/exp4_parallel.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    keep_awake()
    mon = GpuMonitor(args.gpu, args.interval)
    source = check_power_source()
    try:
        if args.model not in ollama_models():
            sys.exit(f"Model not pulled. Run: ollama pull {args.model}")
    except requests.RequestException as e:
        sys.exit(f"Cannot reach Ollama. Is 'ollama serve' running? ({e})")
    quant, _ = ollama_show(args.model)
    prompts = load_prompts(args.prompts)

    # Quick test at the highest level, so a wrong server setting fails early.
    top = max(args.levels)
    print("Loading the model...")
    try:  # same num_ctx as the workers, otherwise Ollama would reload the model
        requests.post(f"{OLLAMA_URL}/api/generate", timeout=600, json={
            "model": args.model, "prompt": "Say hello.", "stream": False, "keep_alive": "15m",
            "options": {"num_predict": 8, "num_ctx": args.num_ctx, "temperature": 0},
        }).raise_for_status()
    except requests.RequestException as e:
        sys.exit(f"Could not load the model: {e}")
    print(f"Checking that the server really runs {top} requests at once...")
    load = Load(args.model, prompts, top, args.num_predict, args.num_ctx)
    time.sleep(min(25, args.warmup))
    t1 = time.perf_counter()
    share = gpu_share(args.model)
    load.stop()
    if load.errors:
        sys.exit(f"Ollama error: {load.errors[0]}")
    _, active = window_stats(load.finished, t1 - min(10, args.warmup / 2), t1)
    print(f"  {active:.1f} requests active on average")
    if active < 0.8 * top:
        sys.exit(f"STOPPED: expected about {top} active requests. Quit Ollama from the system tray "
                 f"and start it with OLLAMA_NUM_PARALLEL={top}.")
    if share is not None and share < 0.999:
        sys.exit(f"STOPPED: only {share:.0%} of the model fits in VRAM.")

    summary = []
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n in args.levels:
            print(f"\n=== {n} concurrent request(s) ===")
            print(f"  measuring for about {(args.warmup + args.windows * args.window_seconds) / 60:.0f} min...")
            load = Load(args.model, prompts, n, args.num_predict, args.num_ctx)
            time.sleep(args.warmup)
            sampler = Sampler(mon, args.interval)
            start = time.perf_counter()
            time.sleep(args.windows * args.window_seconds)
            sampler.stop()
            load.stop()
            if load.errors:
                sys.exit(f"Ollama error: {load.errors[0]}")
            got = []
            for k in range(args.windows):
                t0 = start + k * args.window_seconds
                t1 = t0 + args.window_seconds
                rows = sampler.window(t0, t1)
                tokens, active = window_stats(load.finished, t0, t1)
                power, dur = time_weighted_power(rows), t1 - t0
                tps, jpt = tokens / dur, power * dur / tokens
                w.writerow({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "mode": args.mode, "power_source": source, "gpu": mon.name,
                    "model": args.model, "quant": quant, "concurrency": n, "window": k + 1,
                    "duration_s": dur, "active_streams": round(active, 2),
                    "tokens": round(tokens, 1), "tok_per_s": round(tps, 2),
                    "tok_per_s_per_stream": round(tps / n, 2), "avg_power_w": round(power, 2),
                    "energy_j": round(power * dur, 2), "j_per_token": round(jpt, 4),
                    "gpu_clock_mhz": round(statistics.median(r[2] for r in rows)),
                    "mem_clock_mhz": round(statistics.median(r[3] for r in rows)),
                    "temp_c": max(r[4] for r in rows)})
                got.append((jpt, tps, power))
                print(f"  window {k + 1}/{args.windows} | {power:5.1f} W | {tps:6.1f} tok/s total | "
                      f"{tps / n:5.1f} per request | {jpt:.3f} J/tok | {max(r[4] for r in rows)} C")
            f.flush()
            summary.append((n, *(statistics.median(g[i] for g in got) for i in range(3))))

    ollama_unload(args.model)
    print("\nMedians:")
    for n, jpt, tps, pw in summary:
        print(f"  >> {n} concurrent | {jpt:.3f} J/token | {tps:6.1f} tok/s total | "
              f"{tps / n:5.1f} per request | {pw:.1f} W")
    print(f"\nSaved: {args.out}\a")
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
