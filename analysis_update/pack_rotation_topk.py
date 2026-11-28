"""Principal angle between the top-k singular subspaces of consecutive blocks.

Same idea as the C3 rotation figure, but for subspaces of dimension k=1,3,10
instead of only the top singular vector. A large principal angle means the
amplifying subspace rotates from one block to the next; a small one means the same
directions keep being amplified.

Data: run_topk.py -> theta[token, layer, {k=1,3,10}].
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from style import plt, save

NAME = {"ds15": "DeepSeek-1.5B", "qwen25": "Qwen2.5-3B", "qwen34": "Qwen3-4B",
        "qwen35": "Qwen3.5-2B", "phi": "Phi-4-mini", "mamba": "Mamba-130m",
        "pythia": "Pythia-410m", "randqwen": "randQwen",
        "qwen314": "Qwen3-14B", "ds14": "DeepSeek-14B", "phi4": "Phi-4"}
ORDER = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "qwen314", "ds14", "phi4",
         "mamba", "pythia", "randqwen"]

D = {}
for tag in ORDER:
    p = os.path.join(HERE, "results/update", f"topk_{tag}", "topk.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p, allow_pickle=True)
    if "theta" not in z.files:
        continue
    th = z["theta"].astype(float)
    if not np.isfinite(th).any():
        continue
    D[tag] = th

fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8))
for ax, (j, kk) in zip(axes, enumerate([1, 3, 10])):
    tags = [t for t in ORDER if t in D]
    data, labels = [], []
    for t in tags:
        v = D[t][:, :, j].ravel()
        v = v[np.isfinite(v) & (v > 0)]
        if len(v) < 10:
            continue
        data.append(v)
        labels.append(NAME.get(t, t))
    if not data:
        ax.axis("off"); continue
    bp = ax.violinplot(data, showextrema=False, widths=0.85)
    for i, b in enumerate(bp["bodies"]):
        b.set_facecolor(COL.get(labels[i], "gray")); b.set_alpha(0.55)
    for i, v in enumerate(data):
        lo, hi = np.percentile(v, [25, 75])
        ax.plot([i + 1, i + 1], [lo, hi], color="k", lw=1.2)
        ax.plot(i + 1, np.median(v), "o", color="white", mec=COL.get(labels[i], "k"), mew=2, ms=6)
    ax.axhline(90, color="k", ls="--", lw=1.0, label="orthogonal (90$^\\circ$)")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.8)
    ax.set_ylim(40, 95)
    ax.set_ylabel(f"principal angle between consecutive top-{kk} spaces (deg)")
    ax.set_title(f"({'abc'[j]}) $k$={kk}", loc="left")
    ax.legend(fontsize=7.0); ax.grid(alpha=0.3, axis="y")
fig.suptitle("Rotation of the amplifying subspace between consecutive blocks (white dot = median, bar = IQR)", fontsize=11.2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "pack_rotation_topk.png")
for j, kk in enumerate([1, 3, 10]):
    med = {NAME.get(t, t): round(float(np.nanmedian(D[t][:, :, j])), 1) for t in D if t in D}
    print(f"k={kk}", med)
