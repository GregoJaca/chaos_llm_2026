"""Compare L1600 (all prompts) vs L3000 (prompt 1) curves per model."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))

models = sorted(set(m["model"] for m in man.values()))
fig, axes = plt.subplots(3, 4, figsize=(15, 9))
for ax, name in zip(axes.flat, models):
    for camp, c in (("L1600", "#1f77b4"), ("L3000", "#d62728")):
        k = f"{name}__{camp}"
        if k not in man:
            continue
        t, med, lo, hi = z[k + "__t"], z[k + "__med"], z[k + "__lo"], z[k + "__hi"]
        ax.fill_between(t, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(t, med, color=c, lw=1.3, label=f"{camp} ({man[k]['n_dirs']}d, {man[k]['n_pairs']}p)")
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=.6)
    ax.set_title(name, fontsize=9)
    ax.grid(alpha=.25, which="both")
    ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "analysis_loop_fit", "qc_campaigns.png"), dpi=130)
print("saved")
