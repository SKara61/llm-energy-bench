#!/usr/bin/env python3
"""
Score GSM8K answers and combine accuracy with energy.

Reads:
  prompts_gsm8k.jsonl             (questions + reference answers)
  results/exp1b_gsm8k_v2.csv         (energy per request, from bench.py)
  results/exp1b_gsm8k_v2.responses.jsonl

Writes:
  results/summary_exp1b.csv
  results/figures/exp1b_energy_per_correct.png
  results/figures/exp1b_accuracy_vs_energy.png

Usage:
    python score_quality.py
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROMPTS = "prompts_gsm8k.jsonl"
CSV = "results/exp1b_gsm8k_v2.csv"
RESP = "results/exp1b_gsm8k_v2.responses.jsonl"
FIG = "results/figures"
os.makedirs(FIG, exist_ok=True)

LABEL = {
    "qwen2.5:3b-instruct-q4_K_M": ("3B", "Q4"),
    "qwen2.5:3b-instruct-q8_0": ("3B", "Q8"),
    "qwen2.5:3b-instruct-fp16": ("3B", "FP16"),
    "qwen2.5:7b": ("7B", "Q4"),
    "qwen2.5:7b-instruct-q8_0": ("7B", "Q8"),
}
C_3B, C_7B = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_answer(text):
    """Number after the last 'Answer:'; otherwise the last number in the text."""
    m = re.findall(r"Answer\s*[:：]\s*\**\s*\$?\s*(" + NUM + ")", text, flags=re.I)
    if not m:
        m = re.findall(NUM, text)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def is_correct(pred, ref):
    return pred is not None and abs(pred - float(ref)) < 1e-6


def main():
    ref = {}
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            ref[p["id"]] = p["answer"]

    resp = pd.read_json(RESP, lines=True)
    resp["pred"] = resp.response.map(extract_answer)
    resp["correct"] = [is_correct(p, ref[i]) for p, i in zip(resp.pred, resp.prompt_id)]
    resp["has_answer_line"] = resp.response.str.contains(r"Answer\s*[:：]", case=False)

    energy = pd.read_csv(CSV)
    watts = energy.energy_j / energy.duration_s
    med = watts.groupby(energy.model).median()
    if (med > 110).any():  # sampled steady-state power is about 90 W
        raise SystemExit("Energy counter is not trustworthy, re-measure:\n" + med.to_string())
    n_high = int((watts > 130).sum())  # 130 W = GPU max TGP
    if n_high:
        print(f"Note: {n_high} short requests imply more than 130 W (counter offset).\n")
    df = energy.merge(resp[["model", "run", "prompt_id", "pred", "correct", "has_answer_line"]],
                      on=["model", "run", "prompt_id"], how="left")
    cap = 512  # --num-predict used for this experiment
    df["truncated"] = df.output_tokens >= cap

    order = [m for m in LABEL if m in set(df.model)]
    g = df.groupby("model")
    s = pd.DataFrame({
        "n": g.size(),
        "accuracy": g.correct.mean(),
        "n_correct": g.correct.sum(),
        "truncated_pct": g.truncated.mean() * 100,
        "answer_line_pct": g.has_answer_line.mean() * 100,
        "j_per_token": g.j_per_token.median(),
        "j_per_question": g.energy_j.mean(),
        "total_energy_j": g.energy_j.sum(),
        "tok_per_s": g.gen_tok_per_s.median(),
    }).reindex(order)
    s["j_per_correct"] = s.total_energy_j / s.n_correct.replace(0, np.nan)
    # The counter adds a roughly fixed offset per request in this session. Fit
    # E = P * t + offset per model and also report energy without the offset.
    fit = {m: np.polyfit(x.duration_s, x.energy_j, 1) for m, x in g}
    s["steady_w"] = [fit[m][0] for m in s.index]
    s["offset_j"] = [fit[m][1] for m in s.index]
    s["j_per_correct_no_offset"] = (s.total_energy_j - s.offset_j * s.n) / s.n_correct
    s["size"] = [LABEL[m][0] for m in s.index]
    s["quant"] = [LABEL[m][1] for m in s.index]
    s.round(4).to_csv("results/summary_exp1b.csv")

    names = [f"{a} {b}" for a, b in zip(s["size"], s["quant"])]
    colors = [C_3B if a == "3B" else C_7B for a in s["size"]]

    # Figure: energy per correct answer
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s.j_per_correct, height=0.6, color=colors, edgecolor="white", linewidth=2)
    for yi, v, acc in zip(y, s.j_per_correct, s.accuracy):
        ax.text(v + s.j_per_correct.max() * 0.02, yi, f"{v:.0f} J  ·  {acc*100:.0f}% correct",
                va="center", fontsize=10, color=INK)
    ax.set_yticks(y, names); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, s.j_per_correct.max() * 1.6)
    ax.set_xlabel("GPU energy per correct answer (J), GSM8K, 50 questions")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Energy per correct answer", loc="left", color=INK, fontsize=13)
    h = [plt.Rectangle((0, 0), 1, 1, color=C_3B), plt.Rectangle((0, 0), 1, 1, color=C_7B)]
    ax.legend(h, ["Qwen2.5 3B", "Qwen2.5 7B"], frameon=False, loc="upper right")
    fig.savefig(os.path.join(FIG, "exp1b_energy_per_correct.png")); plt.close(fig)

    # Figure: accuracy vs energy per question
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for size, c in (("3B", C_3B), ("7B", C_7B)):
        m = s["size"] == size
        ax.scatter(s.j_per_question[m], s.accuracy[m] * 100, s=80, color=c,
                   edgecolor="white", linewidth=2, zorder=3, label=f"Qwen2.5 {size}")
    for x, yv, size, q in zip(s.j_per_question, s.accuracy * 100, s["size"], s["quant"]):
        # 7B labels above; 3B labels below, except Q8, which sits next to Q4
        dy = 8 if size == "7B" or q == "Q8" else -17
        ax.annotate(f"{size} {q}", (x, yv), xytext=(0, dy), textcoords="offset points",
                    ha="center", fontsize=10, color=INK)
    ax.set_xlabel("Average GPU energy per question (J)")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_xlim(0, s.j_per_question.max() * 1.25); ax.set_ylim(0, 105)
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Accuracy vs energy (up and left is better)", loc="left", color=INK, fontsize=13)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(os.path.join(FIG, "exp1b_accuracy_vs_energy.png")); plt.close(fig)

    print("| Model | Quant | Accuracy | Truncated | J/token | J/question | J/correct | J/correct (no offset) | tok/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for _, r in s.iterrows():
        print(f"| {r['size']} | {r['quant']} | {r.accuracy*100:.0f}% | {r.truncated_pct:.0f}% | "
              f"{r.j_per_token:.3f} | {r.j_per_question:.0f} | {r.j_per_correct:.0f} | {r.j_per_correct_no_offset:.0f} | {r.tok_per_s:.0f} |")


if __name__ == "__main__":
    main()
