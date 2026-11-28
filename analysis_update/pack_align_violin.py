"""Violin plots of the perturbation alignment with the top-k expanding subspace.

One figure per k (1, 3, 10). For each model: violin of the alignment over all
(layer, direction, token) samples, white dot = median, bar = IQR, black x = the
chance level sqrt(k/D) for that model's hidden size (the analogue of the 90-degree
line in the angle figure).
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from style import plt, save

D_HID = {"ds15": 1536, "qwen25": 2048, "qwen34": 2560, "qwen35": 2048,
         "phi": 3072, "mamba": 768, "pythia": 1024, "randqwen": 1536,
         "qwen314": 5120, "ds14": 5120, "phi4": 5120, "qwen35_9b": 4096}
NAME = {"ds15": "DeepSeek-1.5B", "qwen25": "Qwen2.5-3B", "qwen34": "Qwen3-4B",
        "qwen35": "Qwen3.5-2B", "phi": "Phi-4-mini", "mamba": "Mamba-130m",
        "pythia": "Pythia-410m", "randqwen": "randQwen",
        "qwen314": "Qwen3-14B", "ds14": "DeepSeek-14B", "phi4": "Phi-4"}
ORDER = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "qwen314", "ds14", "phi4",
         "mamba", "pythia", "randqwen"]
KIDX = {1: 0, 3: 2, 10: 9}

D = {}
for tag in ORDER:
    p = os.path.join(HERE, "results/update", f"topk_{tag}", "topk.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p, allow_pickle=True)
    if "align" not in z.files:
        continue
    D[tag] = z["align"].astype(float)

for kk in (1, 3, 10):
    idx = KIDX[kk]
    tags = [t for t in ORDER if t in D and idx < D[t].shape[-1]]
    if not tags:
        continue
    data, labels, chance, meds = [], [], [], []
    for t in tags:
        v = D[t][:, :, :, idx].ravel()
        v = v[np.isfinite(v)]
        data.append(v)
        labels.append(NAME.get(t, t))
        ch = np.sqrt(kk / D_HID.get(t, 1536))
        chance.append(ch)
        meds.append(np.median(v))
    fig, ax = plt.subplots(figsize=(11.6, 4.9))
    bp = ax.violinplot(data, showextrema=False, widths=0.85)
    for i, b in enumerate(bp["bodies"]):
        b.set_facecolor(COL.get(labels[i], "gray")); b.set_alpha(0.55)
    for i, v in enumerate(data):
        lo, hi = np.percentile(v, [25, 75])
        ax.plot([i + 1, i + 1], [lo, hi], color="k", lw=1.2)
        ax.plot(i + 1, meds[i], "o", color="white", mec=COL.get(labels[i], "k"), mew=2, ms=6)
        ax.plot(i + 1, chance[i], "x", color="k", ms=8, mew=1.8)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.4)
    ax.set_ylabel(rf"fraction of $\delta h_\ell$ in the top-{kk} subspace")
    ax.set_title(f"Alignment with the expanding subspace, $k$={kk}  "
                 f"(white dot = median, bar = IQR, black x = chance $\\sqrt{{k/D}}$)", loc="left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save(fig, f"pack_align_violin_k{kk}.png")
    print(f"k={kk}", dict(zip(labels, np.round(meds, 4))))
