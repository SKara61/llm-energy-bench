#!/usr/bin/env python3
"""Experiment 3 (power modes): summary table and figure from results/exp3_power.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white"})

d = pd.read_csv("results/exp3_power.csv")
s = (d.groupby("mode")
     .agg(runs=("run", "size"), j_per_token=("j_per_token", "median"),
          j_min=("j_per_token", "min"), j_max=("j_per_token", "max"),
          tok_per_s=("tok_per_s", "median"), avg_power_w=("avg_power_w", "median"),
          gpu_clock_mhz=("gpu_clock_mhz", "median"), mem_clock_mhz=("mem_clock_mhz", "median"),
          temp_c=("temp_c", "max"))
     .reindex(["silent", "performance", "turbo"]))
s.round(4).to_csv("results/summary_exp3.csv")
print(s.round(3).to_string())

fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(s.avg_power_w, s.j_per_token, color=GRID, lw=2, zorder=1)
ax.scatter(d.avg_power_w, d.j_per_token, s=70, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
for m, r in s.iterrows():
    right = m == "silent"
    ax.annotate(f"{m.capitalize()}\n{r.j_per_token:.2f} J/token, {r.tok_per_s:.0f} tok/s",
                (r.avg_power_w, r.j_per_token), xytext=(12, -4) if right else (0, -40),
                textcoords="offset points", ha="left" if right else "center",
                fontsize=10, color=INK)
ax.set_xlabel("Average GPU power (W)")
ax.set_ylabel("J / token")
ax.set_xlim(40, 125); ax.set_ylim(0, 1.6)
ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Lowest power is not lowest energy (Qwen2.5 7B Q4)", loc="left", color=INK, fontsize=13)
fig.savefig("results/figures/exp3_power_modes.png")
