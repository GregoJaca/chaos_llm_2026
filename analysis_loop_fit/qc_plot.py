"""Quick-look plots: median log-ratio curves from every campaign root, per model."""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "curves.npz"))
man = json.load(open(os.path.join(D, "manifest.json")))

MODELS = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Qwen3.5-9B",
          "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Phi-4", "Mamba-130m",
          "Pythia-410m", "randQwen"]
COL = {"longloop_v4": "#1f77b4", "longloop_v3b": "#ff7f0e", "longloop_v3": "#2ca02c",
       "longloop": "#d62728", "softloop": "#9467bd"}

fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
for ax, name in zip(axes.flat, MODELS):
    for key, m in man.items():
        if m["model"] != name:
            continue
        y = z[key + "__medlr"]
        t = np.arange(len(y))
        ax.plot(t[1:], y[1:], color=COL[m["root"]], lw=1.2,
                label=f'{m["root"]} ({m["n_dirs"]}d,{m["steps"]}s)')
    ax.set_xscale("log")
    ax.set_title(name, fontsize=9)
    ax.axhline(0, color="k", lw=0.6)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=5.5, loc="upper left")
for ax in axes[-1]:
    ax.set_xlabel("t")
for ax in axes[:, 0]:
    ax.set_ylabel(r"median $\log(a_c/a_r)$")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "analysis_loop_fit", "qc_curves.png"), dpi=130)
print("saved qc_curves.png")
