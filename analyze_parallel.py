#!/usr/bin/env python3
"""Experiment 4 (concurrent requests): summary table and figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {8: "#257de0", 4: "#f47230"}
FILES = {  # file: OLLAMA_NUM_PARALLEL used for the server
    "results/exp4_parallel.csv": 8,
    "results/exp4_crossover.csv": 8,
    "results/exp4_slots4.csv": 4,
}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white"})

d = pd.concat([pd.read_csv(f).assign(server_slots=n) for f, n in FILES.items()])
s = (d.groupby(["server_slots", "concurrency"])
     .agg(windows=("window", "size"), j_per_token=("j_per_token", "median"),
          j_min=("j_per_token", "min"), j_max=("j_per_token", "max"),
          tok_per_s=("tok_per_s", "median"), per_request=("tok_per_s_per_stream", "median"),
          avg_power_w=("avg_power_w", "median"), active=("active_streams", "median"))
     .reset_index())
s.round(4).to_csv("results/summary_exp4.csv", index=False)
print(s.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.6, 4.2))
for slots, c in COLOR.items():
    x = s[s.server_slots == slots]
    ax.plot(x.concurrency, x.j_per_token, color=c, lw=2, marker="o", ms=8,
            markeredgecolor="white", label=f"Server with {slots} slots")
val = s.set_index(["server_slots", "concurrency"]).j_per_token
for slots, n, xy, ha in ((8, 1, (10, 4), "left"), (8, 4, (8, 6), "left"),
                         (8, 8, (0, 10), "center"), (4, 4, (0, -17), "center")):
    ax.annotate(f"{val[slots, n]:.2f}", (n, val[slots, n]), xytext=xy,
                textcoords="offset points", ha=ha, fontsize=10, color=INK)
ax.set_xlabel("Concurrent requests"); ax.set_ylabel("J / token")
ax.set_xlim(0.5, 8.5); ax.set_ylim(0, 1.2); ax.set_xticks(range(1, 9))
ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Batching saves most when every slot is busy", loc="left", color=INK, fontsize=13)
ax.legend(frameon=False, loc="upper right")
fig.savefig("results/figures/exp4_parallel.png")
