#!/usr/bin/env python3
"""
LLM inference energy benchmark (Ollama + NVIDIA GPU).

Measures how much GPU energy a local LLM spends per generated token,
using NVML's hardware energy counter (with power-sampling as a fallback).

Example:
    python bench.py --model qwen2.5:7b --runs 3 --tag turbo-plugged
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

import requests

try:
    import pynvml
except ImportError:
    sys.exit("pynvml not found. Install with: pip install nvidia-ml-py")

try:
    import psutil
except ImportError:
    psutil = None

# Use 127.0.0.1, not "localhost": on Windows, "localhost" tries IPv6 (::1) first
# and Ollama only listens on IPv4, adding ~2 s of idle wait to every request.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


# --------------------------------------------------------------------------- #
# GPU monitoring
# --------------------------------------------------------------------------- #
class GpuMonitor:
    """Samples GPU power/temperature in a background thread and reads the
    NVML energy counter at start/stop."""

    def __init__(self, index=0, interval=0.1):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        name = pynvml.nvmlDeviceGetName(self.handle)
        self.name = name.decode() if isinstance(name, bytes) else name
        self.interval = interval
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            self.has_energy_counter = True
        except pynvml.NVMLError:
            self.has_energy_counter = False
        self._samples = []
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._e0 = None

    def power_w(self):
        return pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def _energy_mj(self):
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    def start(self):
        self._samples = []
        self._stop.clear()
        self._e0 = self._energy_mj() if self.has_energy_counter else None
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            try:
                p = self.power_w()
                temp = pynvml.nvmlDeviceGetTemperature(
                    self.handle, pynvml.NVML_TEMPERATURE_GPU)
                self._samples.append((t, p, temp))
            except pynvml.NVMLError:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self._thread.join()
        duration = time.perf_counter() - self._t0

        energy_counter = None
        if self.has_energy_counter:
            energy_counter = (self._energy_mj() - self._e0) / 1000.0  # mJ -> J

        s = self._samples
        energy_integrated = sum(
            (pa + pb) / 2 * (tb - ta)
            for (ta, pa, _), (tb, pb, _) in zip(s, s[1:])
        )
        powers = [p for _, p, _ in s]
        temps = [c for _, _, c in s]
        nan = float("nan")
        return {
            "duration_s": duration,
            "energy_counter_j": energy_counter,
            "energy_integrated_j": energy_integrated,
            "avg_power_w": statistics.mean(powers) if powers else nan,
            "max_power_w": max(powers) if powers else nan,
            "max_temp_c": max(temps) if temps else nan,
            "n_samples": len(s),
        }


# --------------------------------------------------------------------------- #
# Ollama helpers
# --------------------------------------------------------------------------- #
def ollama_models():
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    r.raise_for_status()
    return {m["name"] for m in r.json().get("models", [])}


def ollama_show(model):
    r = requests.post(f"{OLLAMA_URL}/api/show", json={"model": model}, timeout=30)
    r.raise_for_status()
    d = r.json().get("details", {})
    return d.get("quantization_level", ""), d.get("parameter_size", "")


def ollama_unload(model):
    """Evict the model from VRAM so the next model is measured alone."""
    try:
        requests.post(f"{OLLAMA_URL}/api/generate",
                      json={"model": model, "keep_alive": 0}, timeout=60)
    except requests.RequestException:
        pass


def ollama_generate(model, prompt, num_predict, seed):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "15m",
        "options": {"num_predict": num_predict, "temperature": 0, "seed": seed},
    }
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=900)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_prompts(path, limit=None):
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    return prompts[:limit] if limit else prompts


def check_power_source():
    if psutil is None:
        return "unknown"
    batt = psutil.sensors_battery()
    if batt is None:
        return "ac"  # desktop / no battery
    if not batt.power_plugged:
        print("\n  WARNING: laptop is on BATTERY. GPU will be throttled and "
              "results will not be comparable. Plug in the charger.\n")
        return "battery"
    return "ac"


def measure_idle(mon, seconds):
    mon.start()
    time.sleep(seconds)
    m = mon.stop()
    e = m["energy_counter_j"] if m["energy_counter_j"] is not None else m["energy_integrated_j"]
    return e / m["duration_s"]


def keep_awake():
    """Windows: block sleep, display-off and screen saver while this process runs."""
    if sys.platform == "win32":
        import ctypes
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)


def counter_check(mon, model, seconds, skip=3.0):
    """Counter power / sampled power under continuous load (healthy: about 1).

    Sampled power is a moving average that lags on short requests but is
    reliable under steady load, so it can validate the energy counter."""
    stop = threading.Event()
    errors = []

    def load():
        while not stop.is_set():
            try:
                ollama_generate(model, "Write a very long story about a lighthouse.", 1024, 0)
            except requests.RequestException as e:
                errors.append(e)
                return

    t = threading.Thread(target=load, daemon=True)
    t.start()
    time.sleep(skip)
    mon.start()
    time.sleep(seconds)
    m = mon.stop()
    stop.set()
    t.join()
    if errors:
        sys.exit(f"Counter check failed, Ollama error: {errors[0]}")
    counter_w = m["energy_counter_j"] / m["duration_s"]
    return counter_w / m["avg_power_w"], counter_w, m["avg_power_w"]


def wait_for_counter(mon, model, seconds, tolerance, max_minutes):
    """Keep the GPU loaded until the energy counter agrees with sampled power."""
    print("\nChecking the energy counter against sampled power...")
    deadline = time.time() + max_minutes * 60
    good = 0
    while True:
        ratio, cw, sw = counter_check(mon, model, seconds)
        ok = abs(ratio - 1) <= tolerance
        good = good + 1 if ok else 0
        print(f"  counter {cw:6.1f} W | sampled {sw:6.1f} W | ratio {ratio:.2f} "
              f"{'OK' if ok else 'not settled'}")
        if good >= 2:
            return
        if time.time() > deadline:
            sys.exit(f"Energy counter did not settle in {max_minutes:g} min. "
                     "No measurements were taken.")


CSV_FIELDS = [
    "timestamp", "tag", "power_source", "gpu", "model", "quant", "param_size",
    "run", "prompt_id", "category", "prompt_tokens", "output_tokens",
    "duration_s", "load_s", "prompt_eval_s", "eval_s", "ollama_total_s",
    "overhead_s", "gen_tok_per_s", "energy_j", "energy_integrated_j", "counter_avg_w", "energy_method", "idle_w",
    "dynamic_energy_j", "j_per_token", "dynamic_j_per_token",
    "avg_power_w", "max_power_w", "max_temp_c", "n_samples",
]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="LLM inference energy benchmark")
    ap.add_argument("--model", nargs="+", required=True,
                    help="Ollama model name(s), e.g. qwen2.5:7b qwen2.5:7b-instruct-q8_0")
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="use only first N prompts")
    ap.add_argument("--runs", type=int, default=3, help="repetitions per prompt")
    ap.add_argument("--num-predict", type=int, default=256, help="max output tokens")
    ap.add_argument("--idle-seconds", type=float, default=10)
    ap.add_argument("--cooldown", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--interval", type=float, default=0.1, help="power sampling period (s)")
    ap.add_argument("--check-seconds", type=float, default=15,
                    help="length of each energy-counter check window")
    ap.add_argument("--check-tolerance", type=float, default=0.05)
    ap.add_argument("--check-max-minutes", type=float, default=20)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="", help="free label, e.g. turbo-plugged")
    ap.add_argument("--out", default="results/raw.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    resp_path = os.path.splitext(args.out)[0] + ".responses.jsonl"

    power_source = check_power_source()
    mon = GpuMonitor(args.gpu, args.interval)
    method = "nvml_counter" if mon.has_energy_counter else "power_integration"
    print(f"GPU: {mon.name} | energy method: {method} | power: {power_source}")

    try:
        available = ollama_models()
    except requests.RequestException as e:
        sys.exit(f"Cannot reach Ollama at {OLLAMA_URL}. Is it running? ({e})")
    missing = [m for m in args.model if m not in available]
    if missing:
        sys.exit(f"Model(s) not pulled: {missing}. Run: ollama pull <model>")

    prompts = load_prompts(args.prompts, args.limit)
    keep_awake()
    if mon.has_energy_counter:
        wait_for_counter(mon, args.model[0], args.check_seconds,
                         args.check_tolerance, args.check_max_minutes)
    new_file = not os.path.exists(args.out)

    with open(args.out, "a", newline="", encoding="utf-8") as fcsv, \
         open(resp_path, "a", encoding="utf-8") as fresp:
        writer = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()

        for model in args.model:
            quant, psize = ollama_show(model)
            print(f"\n=== {model} ({psize}, {quant}) ===")
            for other in args.model:
                if other != model:
                    ollama_unload(other)

            print("  warm-up (loads model into VRAM)...")
            ollama_generate(model, "Say hello.", 16, seed=0)
            time.sleep(2)

            idle_w = measure_idle(mon, args.idle_seconds)
            print(f"  idle power with model loaded: {idle_w:.1f} W")

            jpt = []
            tps = []
            for run in range(1, args.runs + 1):
                for p in prompts:
                    mon.start()
                    res = ollama_generate(model, p["prompt"], args.num_predict, seed=run)
                    m = mon.stop()

                    out_tok = res.get("eval_count", 0) or 0
                    energy = (m["energy_counter_j"] if m["energy_counter_j"] is not None
                              else m["energy_integrated_j"])
                    dyn = max(energy - idle_w * m["duration_s"], 0.0)
                    eval_s = (res.get("eval_duration", 0) or 0) / 1e9
                    load_s = (res.get("load_duration", 0) or 0) / 1e9
                    pe_s = (res.get("prompt_eval_duration", 0) or 0) / 1e9
                    tot_s = (res.get("total_duration", 0) or 0) / 1e9
                    row = {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "tag": args.tag,
                        "power_source": power_source,
                        "gpu": mon.name,
                        "model": model,
                        "quant": quant,
                        "param_size": psize,
                        "run": run,
                        "prompt_id": p["id"],
                        "category": p.get("category", ""),
                        "prompt_tokens": res.get("prompt_eval_count", 0),
                        "output_tokens": out_tok,
                        "duration_s": round(m["duration_s"], 3),
                        "load_s": round(load_s, 3),
                        "prompt_eval_s": round(pe_s, 3),
                        "eval_s": round(eval_s, 3),
                        "ollama_total_s": round(tot_s, 3),
                        "overhead_s": round(m["duration_s"] - pe_s - eval_s, 3),
                        "gen_tok_per_s": round(out_tok / eval_s, 2) if eval_s else "",
                        "energy_j": round(energy, 3),
                        "energy_integrated_j": round(m["energy_integrated_j"], 3),
                        "counter_avg_w": round(energy / m["duration_s"], 2),
                        "energy_method": method,
                        "idle_w": round(idle_w, 2),
                        "dynamic_energy_j": round(dyn, 3),
                        "j_per_token": round(energy / out_tok, 4) if out_tok else "",
                        "dynamic_j_per_token": round(dyn / out_tok, 4) if out_tok else "",
                        "avg_power_w": round(m["avg_power_w"], 2),
                        "max_power_w": round(m["max_power_w"], 2),
                        "max_temp_c": m["max_temp_c"],
                        "n_samples": m["n_samples"],
                    }
                    writer.writerow(row)
                    fcsv.flush()
                    fresp.write(json.dumps({
                        "model": model, "run": run, "prompt_id": p["id"],
                        "response": res.get("response", ""),
                    }, ensure_ascii=False) + "\n")

                    if out_tok:
                        jpt.append(energy / out_tok)
                    if eval_s:
                        tps.append(out_tok / eval_s)
                    print(f"  run {run} | {p['id']:<12} | {out_tok:>4} tok | "
                          f"{m['avg_power_w']:6.1f} W | {row['j_per_token']} J/tok | "
                          f"load {load_s:.2f}s prompt {pe_s:.2f}s gen {eval_s:.2f}s "
                          f"total {m['duration_s']:.2f}s")
                    time.sleep(args.cooldown)

            if jpt:
                print(f"  >> {model}: median {statistics.median(jpt):.3f} J/token, "
                      f"median {statistics.median(tps):.1f} tok/s")
            ollama_unload(model)
            time.sleep(5)  # let the GPU settle before the next model

    if mon.has_energy_counter:
        ratio, cw, sw = counter_check(mon, args.model[-1], args.check_seconds)
        ollama_unload(args.model[-1])
        ok = abs(ratio - 1) <= args.check_tolerance
        print(f"\nFinal counter check: ratio {ratio:.2f} "
              f"{'OK' if ok else 'WARNING: counter drifted, do not trust energy values'}")

    pynvml.nvmlShutdown()
    print(f"\nSaved: {args.out}\n       {resp_path}")


if __name__ == "__main__":
    main()
