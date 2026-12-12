"""Plot every per-pair (prompt/chunk) median log-ratio curve, per model."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "pairs.npz"))
man = json.load(open(os.path.join(D, "pairs_manifest.json")))
models = sorted(set(m["model"] for m in man.values()), key=lambda n: list(dict.fromkeys(m["model"] for m in man.values())).index(n))

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, name in zip(axes.flat, models):
    for key, m in man.items():
        if m["model"] != name:
            continue
        t = z[key + "__t"]
        ax.plot(t, z[key + "__med"], lw=1.1,
                label=f"p{m['prompt']} c{m['chunk']} L{m['long']} ({m['n_dirs']}d)")
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=.6)
    ax.set_title(name, fontsize=9)
    ax.grid(alpha=.25, which="both")
    ax.legend(fontsize=5.2, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "analysis_loop_fit", "qc_pairs.png"), dpi=130)
print("saved")
