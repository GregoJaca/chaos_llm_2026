"""Discrete (token flips) vs continuous (hidden-state distance) divergence.

Answers "why does independent sampling not explode?":
  * independent sampling flips the token constantly (86-100% of steps differ from
    the reference), so the row IS a different trajectory from t=0;
  * but ||dh_t||/||dh_1|| is O(1) for that mode, because the first flip happens at
    t=0, so the normalisation already contains it;
  * only the soft loop keeps a *matched* token stream (well, it also flips) while the
    state distance grows 10^2-10^4.

Panel (a) is the flip fraction at the end of the run, panel (b) plots the two
divergence measures against each other.
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from style import plt, save
from matplotlib.lines import Line2D

MODELS = [("DeepSeek-1.5B", "ds15"), ("Qwen2.5-3B", "qwen25"), ("Qwen3-4B", "qwen34"),
          ("Phi-4-mini", "phi"), ("Mamba-130m", "mamba"), ("Pythia-410m", "pythia"),
          ("randQwen", "randqwen")]
MODES = [("loop", "#d62728", "soft loop (mean)"), ("replay", "#1f77b4", "replay"),
         ("crn", "#2ca02c", "CRN (shared token)"), ("ind", "#9467bd", "independent")]


def load(tag, mode):
    for root in ("results/longloop", "results/longloop_v3b", "results/longloop_v4"):
        p = os.path.join(HERE, root, tag, "T1.0", mode, "softloop.npz")
        if os.path.exists(p):
            return np.load(p, allow_pickle=True)
    return None


summary = {}
for name, tag in MODELS:
    for mode, _c, _l in MODES:
        z = load(tag, mode)
        if z is None or "top1_rows" not in z.files:
            continue
        t1 = z["top1_rows"].astype(np.int64)
        dh = z["dh"][:, -1, :].astype(float)
        B, T = t1.shape
        flip = (t1[1:] != t1[:1]).mean()
        a = dh[1:] / np.maximum(dh[1:, [1]], 1e-30)
        grow = float(np.median(a[:, int(0.8 * T):]))
        summary.setdefault(name, {})[mode] = dict(flip=float(flip), grow=grow, T=int(T))

fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.0))
ax = axes[0]
names = [n for n, _ in MODELS if n in summary]
x = np.arange(len(names))
for j, (mode, c, lab) in enumerate(MODES):
    vals = [summary[n].get(mode, {}).get("flip", np.nan) for n in names]
    ax.bar(x + (j - 1.5) * 0.2, vals, width=0.19, color=c, label=lab)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.4)
ax.set_ylabel("fraction of tokens whose argmax differs from the reference")
ax.set_title("(a) Discrete divergence: a different token stream", loc="left")
ax.legend(fontsize=7.2); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
for name, tag in MODELS:
    for mode, c, lab in MODES:
        d = summary.get(name, {}).get(mode)
        if not d:
            continue
        ax.scatter(d["flip"], d["grow"], color=c, s=60, edgecolor="k", linewidth=0.5, zorder=3)
ax.set_yscale("log")
ax.set_xlabel("fraction of tokens differing from the reference")
ax.set_ylabel(r"$\|\delta h_T\|/\|\delta h_1\|$  at the end of the run")
ax.set_title("(b) Token flips give $O(1)$; only mean feedback grows", loc="left")
ax.grid(True, which="both", alpha=0.3)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=lab) for _, c, lab in MODES],
          fontsize=7.2)

ax = axes[2]
for name, tag in MODELS:
    for mode, c, lab in MODES:
        z = load(tag, mode)
        if z is None:
            continue
        dh = z["dh"][:, -1, :].astype(float)
        m = np.median(dh[1:], axis=0)
        ax.plot(np.arange(len(m))[1:], np.maximum(m[1:], 1e-9), color=c, lw=1.0,
                alpha=0.85, label=lab if name == MODELS[0][0] else None)
ax.set_yscale("log")
ax.set_xlabel("step $t$")
ax.set_ylabel(r"median $\|\delta h_t\|$ (absolute, model units)")
ax.set_title("(c) Absolute divergence: the scales differ by $10^3$", loc="left")
ax.legend(fontsize=7.2)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "pack_loop_flips.png")

json.dump(summary, open(os.path.join(HERE, "analysis_update", "pack_loop_flips.json"), "w"), indent=1)
for n in names:
    print(n, {m: (round(v["flip"], 2), round(v["grow"], 1)) for m, v in summary[n].items()})
