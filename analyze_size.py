#!/usr/bin/env python3
"""Experiment 2 (model size, steady-load method): table, fit and figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"3B": "#257de0", "7B": "#f47230", "14B": "#1a9e77"}
INFO = {  # size, quant, weights (GB), parameters (billions)
    "qwen2.5:3b-instruct-q4_K_M": ("3B", "Q4", 1.9, 3.09),
    "qwen2.5:3b-instruct-q8_0": ("3B", "Q8", 3.3, 3.09),
    "qwen2.5:3b-instruct-fp16": ("3B", "FP16", 6.2, 3.09),
    "qwen2.5:7b": ("7B", "Q4", 4.7, 7.62),
    "qwen2.5:7b-instruct-q8_0": ("7B", "Q8", 8.1, 7.62),
    "qwen2.5:14b": ("14B", "Q4", 9.0, 14.8),
}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white"})

d = pd.read_csv("results/exp2_size.csv")
s = (d.groupby("model").agg(runs=("run", "size"), j_per_token=("j_per_token", "median"),
                            tok_per_s=("tok_per_s", "median"), avg_power_w=("avg_power_w", "median"),
                            gpu_clock_mhz=("gpu_clock_mhz", "median"))
     .reindex(INFO))
for i, c in enumerate(["size", "quant", "weights_gb", "params_b"]):
    s[c] = [INFO[m][i] for m in s.index]
s["j_per_gb"] = s.j_per_token / s.weights_gb
s.round(4).to_csv("results/summary_exp2.csv")

k, b = np.polyfit(s.weights_gb, s.j_per_token, 1)
r2 = np.corrcoef(s.weights_gb, s.j_per_token)[0, 1] ** 2
print(s.round(3).to_string())
print(f"\nJ/token = {k:.3f} * GB + {b:.3f}  (R^2 = {r2:.2f})")

fig, ax = plt.subplots(figsize=(6.4, 4.2))
xs = np.array([0, 10])
ax.plot(xs, k * xs + b, color=INK2, lw=1.5, ls="--", zorder=1)
for size, c in COLOR.items():
    m = s["size"] == size
    ax.scatter(s.weights_gb[m], s.j_per_token[m], s=80, color=c, edgecolor="white",
               linewidth=2, zorder=3, label=f"Qwen2.5 {size}")
for _, r in s.iterrows():
    up = r.j_per_token > k * r.weights_gb + b
    ax.annotate(f"{r['size']} {r['quant']}", (r.weights_gb, r.j_per_token),
                xytext=(-6, 7) if up else (6, -14), textcoords="offset points",
                ha="right" if up else "left", fontsize=10, color=INK)
ax.text(0.03, 0.95, f"fit: {k:.2f} J/token per GB + {b:.2f}  (R² = {r2:.2f})",
        transform=ax.transAxes, fontsize=10, color=INK2, va="top")
ax.set_xlabel("Model weights (GB)"); ax.set_ylabel("J / token")
ax.set_xlim(0, 10); ax.set_ylim(0, 2.4)
ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Bytes explain most of the energy, not all", loc="left", color=INK, fontsize=13)
ax.legend(frameon=False, loc="lower right")
fig.savefig("results/figures/exp2_j_vs_weights.png")
