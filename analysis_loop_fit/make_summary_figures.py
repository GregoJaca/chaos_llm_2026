"""Summary figures: old exponential vs new fit, and full vs growth-window R2."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
H1 = json.load(open(os.path.join(HERE, "analysis_loop_fit", "fits_l1600.json")))
ORDER = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B", "Phi-4", "Mamba-130m",
         "Pythia-410m", "randQwen"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                     "mathtext.fontset": "dejavuserif", "font.size": 12,
                     "axes.titlesize": 13, "axes.labelsize": 13,
                     "legend.fontsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

old, new, nform = [], [], []
for m in ORDER:
    key = m + "__L1600"
    fits = {f["name"]: f for f in H1[key]["fits"]}
    old.append(fits["exp0"]["r2"])
    new.append(F[key]["ratio"]["r2"])
    nform.append(F[key]["ratio"]["name"])

fig, ax = plt.subplots(figsize=(13.5, 5.0))
x = np.arange(len(ORDER))
ax.bar(x - 0.2, old, width=0.38, color="#9ecae1", label=r"current form $A(1-e^{-t/\tau})$")
ax.bar(x + 0.2, new, width=0.38, color="#d62728", label="selected fit (this work)")
for i, (a, b) in enumerate(zip(old, new)):
    ax.text(i, max(a, b) + 0.012, f"+{b-a:.2f}", ha="center", va="bottom", fontsize=9.5,
            color="#7f0000")
ax.set_xticks(x)
ax.set_xticklabels(ORDER, rotation=22, ha="right")
ax.set_ylabel(r"$R^2$ on $\log(a_{\rm closed}/a_{\rm replay})$")
ax.set_ylim(0, 1.08)
ax.axhline(0.9, color="k", ls=":", lw=0.7)
ax.set_title("Feedback-ratio fit quality: current exponential vs selected law (1600-token, all-prompt data)", loc="left")
ax.legend(loc="lower left", ncol=2, frameon=False)
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fit_quality_old_vs_new.{ext}"), dpi=160,
                bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# scatter full vs growth-window R2, ratio and closed
fig, ax = plt.subplots(figsize=(7.2, 5.4))
for which, marker, col, lab in (("ratio", "o", "#d62728", "ratio"),
                                ("closed", "s", "#1f77b4", "closed loop")):
    xs = [F[m + "__L1600"][which]["r2"] for m in ORDER]
    ys = [F[m + "__L1600"][which]["r2_growth"] for m in ORDER]
    ax.scatter(xs, ys, marker=marker, s=55, color=col, alpha=0.85, label=lab)
ax.plot([0, 1], [0, 1], "k:", lw=0.8)
ax.set_xlabel(r"$R^2$ on full curve")
ax.set_ylabel(r"$R^2$ on growth window (post-saturation tail removed)")
ax.set_xlim(0.55, 1.01); ax.set_ylim(0.55, 1.01)
ax.legend(frameon=False)
ax.grid(alpha=0.25)
ax.set_title("Removing the saturated tail raises every fit", loc="left")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fit_quality_full_vs_growth.{ext}"), dpi=160,
                bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print("wrote summary figures")
