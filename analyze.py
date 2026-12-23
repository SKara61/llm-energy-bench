#!/usr/bin/env python3
"""
Analyze Experiment 1 (quantization) and produce figures + a summary table.

- Merges results/exp1_quant.csv with results/exp1_quant_rerun.csv: models that
  were re-measured are taken from the rerun file.
- Flags "throttled" rows (generation speed < 60% of that model's clean median).
  These came from the laptop's screen-off power policy and are reported
  separately, not mixed into the main results.

Usage:
    python analyze.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = "results"
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

# Model weight sizes as listed by `ollama list` (GB).
WEIGHTS_GB = {
    "qwen2.5:3b-instruct-q4_K_M": 1.9,
    "qwen2.5:3b-instruct-q8_0": 3.3,
    "qwen2.5:3b-instruct-fp16": 6.2,
    "qwen2.5:7b": 4.7,
    "qwen2.5:7b-instruct-q8_0": 8.1,
}
LABEL = {
    "qwen2.5:3b-instruct-q4_K_M": ("3B", "Q4"),
    "qwen2.5:3b-instruct-q8_0": ("3B", "Q8"),
    "qwen2.5:3b-instruct-fp16": ("3B", "FP16"),
    "qwen2.5:7b": ("7B", "Q4"),
    "qwen2.5:7b-instruct-q8_0": ("7B", "Q8"),
}
ORDER = list(LABEL)

# Validated categorical slots (light surface) + text inks.
C_3B, C_7B = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# --------------------------------------------------------------------------- #
main = pd.read_csv(os.path.join(RES, "exp1_quant.csv"))
rerun_path = os.path.join(RES, "exp1_quant_rerun.csv")
rerun = pd.read_csv(rerun_path) if os.path.exists(rerun_path) else main.iloc[0:0]

redone = set(rerun["model"])
clean = pd.concat([main[~main.model.isin(redone)], rerun], ignore_index=True)

# Throttled rows from the original run of the re-measured models
ref_tps = clean.groupby("model")["gen_tok_per_s"].median()
orig = main[main.model.isin(redone)].copy()
orig["ref_tps"] = orig.model.map(ref_tps)
throttled = orig[orig.gen_tok_per_s < 0.6 * orig.ref_tps]

# Sanity: the clean set must not contain throttled rows
clean["ref_tps"] = clean.model.map(ref_tps)
assert (clean.gen_tok_per_s >= 0.6 * clean.ref_tps).all(), "throttled rows in clean set"

agg = (clean.groupby("model")
       .agg(n=("run", "size"),
            j_per_token=("j_per_token", "median"),
            j_per_token_p25=("j_per_token", lambda s: s.quantile(.25)),
            j_per_token_p75=("j_per_token", lambda s: s.quantile(.75)),
            dynamic_j_per_token=("dynamic_j_per_token", "median"),
            tok_per_s=("gen_tok_per_s", "median"),
            avg_power_w=("avg_power_w", "median"),
            idle_w=("idle_w", "median"),
            max_temp_c=("max_temp_c", "max"))
       .reindex(ORDER))
agg["size"] = [LABEL[m][0] for m in agg.index]
agg["quant"] = [LABEL[m][1] for m in agg.index]
agg["weights_gb"] = [WEIGHTS_GB[m] for m in agg.index]
agg.round(4).to_csv(os.path.join(RES, "summary_exp1.csv"))

# --------------------------------------------------------------------------- #
# Figure 1: J/token per configuration
fig, ax = plt.subplots(figsize=(7, 3.6))
y = np.arange(len(agg))[::-1]
colors = [C_3B if s == "3B" else C_7B for s in agg["size"]]
err = np.vstack([agg.j_per_token - agg.j_per_token_p25,
                 agg.j_per_token_p75 - agg.j_per_token])
ax.barh(y, agg.j_per_token, height=0.6, color=colors, edgecolor="white", linewidth=2)
ax.errorbar(agg.j_per_token, y, xerr=err, fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
for yi, v, tps in zip(y, agg.j_per_token, agg.tok_per_s):
    ax.text(v + 0.04, yi, f"{v:.2f} J/token  ·  {tps:.0f} tok/s",
            va="center", fontsize=10, color=INK)
ax.set_yticks(y, [f"{s} {q}" for s, q in zip(agg["size"], agg["quant"])])
ax.set_xlabel("GPU energy per generated token (J), median of 60 requests")
ax.set_xlim(0, agg.j_per_token.max() * 1.7)
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.set_title("Lower precision = less energy per token", loc="left", color=INK, fontsize=13)
handles = [plt.Rectangle((0, 0), 1, 1, color=C_3B), plt.Rectangle((0, 0), 1, 1, color=C_7B)]
ax.legend(handles, ["Qwen2.5 3B", "Qwen2.5 7B"], frameon=False, loc="upper right")
fig.savefig(os.path.join(FIG, "exp1_j_per_token.png"))
plt.close(fig)

# --------------------------------------------------------------------------- #
# Figure 2: J/token vs weight size (memory-bandwidth bound)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
x = agg.weights_gb.values; yv = agg.j_per_token.values
k, b = np.polyfit(x, yv, 1)
r2 = np.corrcoef(x, yv)[0, 1] ** 2
xs = np.linspace(0, x.max() * 1.08, 50)
ax.plot(xs, k * xs + b, color=INK2, lw=1.5, ls="--", zorder=1)
for size, c in (("3B", C_3B), ("7B", C_7B)):
    m = agg["size"] == size
    ax.scatter(agg.weights_gb[m], agg.j_per_token[m], s=80, color=c, edgecolor="white",
               linewidth=2, zorder=3, label=f"Qwen2.5 {size}")
for xi, yi, q in zip(x, yv, agg["quant"]):
    ax.annotate(q, (xi, yi), xytext=(7, -4), textcoords="offset points", fontsize=10, color=INK)
ax.text(0.03, 0.95, f"fit: {k:.3f} J/token per GB + {b:.2f}   (R² = {r2:.2f})",
        transform=ax.transAxes, fontsize=10, color=INK2, va="top")
ax.set_xlabel("Model weights (GB)")
ax.set_ylabel("J / token")
ax.set_xlim(0, x.max() * 1.1); ax.set_ylim(0, yv.max() * 1.2)
ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Energy per token tracks how many bytes are read", loc="left", color=INK, fontsize=13)
ax.legend(frameon=False, loc="lower right")
fig.savefig(os.path.join(FIG, "exp1_j_vs_weights.png"))
plt.close(fig)

# --------------------------------------------------------------------------- #
# Figure 3: screen-off throttling
thr = None
if len(throttled):
    thr = (throttled.groupby("model")
           .agg(n=("run", "size"), j_per_token=("j_per_token", "median"),
                tok_per_s=("gen_tok_per_s", "median"), avg_power_w=("avg_power_w", "median")))
    models = [m for m in ORDER if m in thr.index]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    yy = np.arange(len(models))[::-1]
    h = 0.36
    on = [agg.loc[m, "j_per_token"] for m in models]
    off = [thr.loc[m, "j_per_token"] for m in models]
    ax.barh(yy + h / 2, on, height=h, color=C_3B, edgecolor="white", linewidth=2, label="Screen on")
    ax.barh(yy - h / 2, off, height=h, color=C_7B, edgecolor="white", linewidth=2, label="Screen off (throttled)")
    for m, yi in zip(models, yy):
        ax.text(agg.loc[m, "j_per_token"] + 0.08, yi + h / 2,
                f"{agg.loc[m, 'j_per_token']:.2f} J · {agg.loc[m, 'avg_power_w']:.0f} W · {agg.loc[m, 'tok_per_s']:.0f} tok/s",
                va="center", fontsize=9, color=INK)
        ax.text(thr.loc[m, "j_per_token"] + 0.08, yi - h / 2,
                f"{thr.loc[m, 'j_per_token']:.2f} J · {thr.loc[m, 'avg_power_w']:.0f} W · {thr.loc[m, 'tok_per_s']:.0f} tok/s",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(yy, [" ".join(LABEL[m]) for m in models])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(off) * 1.75)
    ax.set_xlabel("J / token (median)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Screen-off power policy: ~32 W cap, 4x the energy per token",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.savefig(os.path.join(FIG, "exp1_screen_off_throttle.png"))
    plt.close(fig)

# --------------------------------------------------------------------------- #
print("Clean results (median of 60 requests per model):\n")
print("| Model | Quant | Weights (GB) | J/token | Dynamic J/token | tok/s | Avg power (W) |")
print("|---|---|---|---|---|---|---|")
for _, r in agg.iterrows():
    print(f"| {r['size']} | {r['quant']} | {r.weights_gb:.1f} | {r.j_per_token:.3f} | "
          f"{r.dynamic_j_per_token:.3f} | {r.tok_per_s:.0f} | {r.avg_power_w:.0f} |")
print(f"\nLinear fit: J/token = {k:.3f} * GB + {b:.3f}  (R^2 = {r2:.3f})")
if thr is not None:
    print(f"\nThrottled rows excluded: {len(throttled)}")
    print(thr.round(3).to_string())
