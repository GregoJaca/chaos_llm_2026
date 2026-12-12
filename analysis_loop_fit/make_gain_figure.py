"""Bar chart of growth-window R2: old exponential vs selected fit."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
rows = list(csv.DictReader(open(os.path.join(OUT, "fit_quality_comparison.csv"))))
rows = [r for r in rows if "L3000" not in r["model"]]
labels = [r["model"] for r in rows]
old = np.array([float(r["old_g"]) for r in rows])
new = np.array([float(r["new_g"]) for r in rows])

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                     "mathtext.fontset": "dejavuserif", "font.size": 12,
                     "axes.titlesize": 13, "axes.labelsize": 13,
                     "legend.fontsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(13.5, 5.0))
x = np.arange(len(labels))
ax.bar(x - 0.2, old, width=0.38, color="#9ecae1", label=r"current $A(1-e^{-t/\tau})$")
ax.bar(x + 0.2, new, width=0.38, color="#d62728", label="selected fit")
for i, (a, b) in enumerate(zip(old, new)):
    ax.text(i, max(a, b) + 0.012, f"+{b-a:.2f}", ha="center", va="bottom", fontsize=9.5,
            color="#7f0000")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right")
ax.set_ylabel(r"$R^2$ on growth window")
ax.set_ylim(0, 1.08)
ax.axhline(0.9, color="k", ls=":", lw=0.7)
ax.set_title("Fit quality after removing the saturated tail (all-prompt, 1600-token data)", loc="left")
ax.legend(loc="lower left", ncol=2, frameon=False)
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fit_quality_growth_old_vs_new.{ext}"), dpi=160,
                bbox_inches="tight", pad_inches=0.04)
print("wrote growth bar chart")
