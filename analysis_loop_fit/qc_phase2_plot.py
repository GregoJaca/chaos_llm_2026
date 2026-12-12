"""QC: pooled phase2 median curves, closed / replay / log-ratio, all models."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2.npz"))
man = json.load(open(os.path.join(D, "phase2_manifest.json")))

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, (name, m) in zip(axes.flat, man.items()):
    t = z[name + "__t"]
    med, lo, hi = z[name + "__med"], z[name + "__lo"], z[name + "__hi"]
    ax.fill_between(t, lo, hi, color="#2ca02c", alpha=0.18, lw=0)
    ax.plot(t, med, color="#2ca02c", lw=1.2, label="median log ratio")
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"{name} [{m['campaign']}, {m['n_dirs']} dirs]", fontsize=8.5)
    ax.grid(alpha=0.25, which="both")
    ax.set_xlabel("token t", fontsize=7.5); ax.set_ylabel("log(a_c/a_r)", fontsize=7.5)
fig.suptitle("Phase-2 pooled matched pairs at T=1 (all available prompts/chunks)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(HERE, "analysis_loop_fit", "qc_phase2.png"), dpi=130)
print("saved")

# print representative values
print("\nname              t=9     t=41    t=105   t=297   t=801   t=1593   t=2993")
for name, m in man.items():
    t = z[name + "__t"]; med = z[name + "__med"]
    vals = []
    for tt in [9, 41, 105, 297, 801, 1593, 2993]:
        if tt <= t[-1]:
            vals.append(f"{med[np.argmin(abs(t-tt))]:+6.2f}")
        else:
            vals.append("   -  ")
    print(f"{name:<16} " + " ".join(vals))
