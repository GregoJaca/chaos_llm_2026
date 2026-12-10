"""QC grid of the selected final fits (ratio and closed loop)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from predict import pred

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
keys = list(F)

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, key in zip(axes.flat, keys):
    rec = F[key]
    t = z[key + "__t"]
    y = z[key + "__med"]
    lo, hi = z[key + "__lo"], z[key + "__hi"]
    ax.fill_between(t, np.exp(lo), np.exp(hi), color="#2ca02c", alpha=0.15, lw=0)
    ax.plot(t, np.exp(y), color="#2ca02c", lw=1.2)
    r = rec["ratio"]
    tt = np.linspace(1, t[-1], 500)
    ax.plot(tt, np.exp(pred(r["name"], np.array(r["p"]), tt)), "k--", lw=1.4,
            label=f"{r['name']} R2={r['r2']:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(rec["model"], fontsize=9)
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(alpha=.25, which="both")
    ax.set_xlabel("t"); ax.set_ylabel("ratio")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "analysis_loop_fit", "qc_final_ratio.png"), dpi=130)

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, key in zip(axes.flat, keys):
    rec = F[key]
    t = z[key + "__t"]
    y = z[key + "__medc"]
    lo, hi = z[key + "__loc"], z[key + "__hic"]
    ax.fill_between(t, lo, hi, color="#1f77b4", alpha=0.15, lw=0)
    ax.plot(t, y, color="#1f77b4", lw=1.2)
    c = rec["closed"]
    tt = np.linspace(1, t[-1], 500)
    ax.plot(tt, np.exp(pred(c["name"], np.array(c["p"]), tt)), "k--", lw=1.4,
            label=f"{c['name']} R2={c['r2']:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(rec["model"], fontsize=9)
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(alpha=.25, which="both")
    ax.set_xlabel("t"); ax.set_ylabel("a_c")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "analysis_loop_fit", "qc_final_closed.png"), dpi=130)
print("saved QC")
