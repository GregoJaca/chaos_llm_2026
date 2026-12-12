"""Bar chart: median per-trajectory single-Hill R2 per model."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(os.path.join(HERE, "analysis_loop_fit", "fits_pairs.json")))
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
ORDER = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B", "Phi-4", "Mamba-130m",
         "Pythia-410m", "randQwen"]
vals, ns = [], []
for m in ORDER:
    r = np.array(P[m]["hill1"]["r2"])
    vals.append(float(np.median(r))); ns.append(len(r))

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                     "mathtext.fontset": "dejavuserif", "font.size": 12,
                     "axes.titlesize": 13, "axes.labelsize": 13,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(13.0, 4.6))
x = np.arange(len(ORDER))
cols = ["#d62728" if m in ("Qwen2.5-3B", "Qwen3.5-9B", "Mamba-130m", "Phi-4", "Pythia-410m") else "#4c78a8" for m in ORDER]
ax.bar(x, vals, color=cols, width=0.7)
for i, (v, n) in enumerate(zip(vals, ns)):
    ax.text(i, v + 0.012, f"{v:.2f}\n({n})", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(ORDER, rotation=22, ha="right")
ax.set_ylabel("median per-trajectory $R^2$ (single Hill)")
ax.set_ylim(0, 1.1)
ax.axhline(0.8, color="k", ls=":", lw=0.7)
ax.set_title("Does one trajectory follow the single-channel Hill law? (number of trajectories in parentheses)", loc="left")
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fit_quality_per_trajectory.{ext}"), dpi=160,
                bbox_inches="tight", pad_inches=0.04)
print("wrote per-trajectory bar chart")
