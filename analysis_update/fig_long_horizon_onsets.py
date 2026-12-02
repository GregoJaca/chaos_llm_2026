"""How concentrated are the onsets?  Share of diverged directions that flip at
the single most common onset token, per model, for independent AR and the
closed soft loop.

Output: long_horizon_onset_concentration.png
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from horizon import load_ar, load_loop, div_stats
from looputil import TAGS
from style import plt, save

MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]
COLS = {"AR": "#1f77b4", "loop": "#d62728"}


def concentration(d):
    if d is None or d.get("top1_rows") is None:
        return None
    on = div_stats(d["top1_rows"])["onset"]
    ok = on >= 0
    if not ok.any():
        return None
    t, c = Counter(on[ok].tolist()).most_common(1)[0]
    return c / ok.sum(), t, int(ok.sum())


fig, ax = plt.subplots(figsize=(7.4, 6.4))
y = np.arange(len(MODELS))[::-1]
h = 0.36
for j, (lbl, loader) in enumerate((("AR", load_ar),
                                   ("loop", lambda t: load_loop(t, "loop")))):
    vals, toks, ns = [], [], []
    for name in MODELS:
        c = concentration(loader(TAGS[name]))
        vals.append(c[0] if c else np.nan)
        toks.append(c[1] if c else -1)
        ns.append(c[2] if c else 0)
    yy = y + (0.5 - j) * h
    ax.barh(yy, vals, height=h, color=COLS[lbl], label=f"independent AR" if lbl == "AR" else "closed soft loop")
    for yi, v, t, n in zip(yy, vals, toks, ns):
        if np.isfinite(v):
            ax.text(v + 0.015, yi, f"t={t} ({n})", va="center", fontsize=6.2, color="#333333")
ax.set_yticks(y, MODELS, fontsize=8)
ax.set_xlim(0, 1.18)
ax.set_xlabel("share of diverged directions at the single most common onset token", fontsize=8.2)
ax.set_title("Divergence concentrates on a few near-tie 'decision points'", fontsize=10)
ax.axvline(1.0, color="#cccccc", lw=0.8)
ax.grid(axis="x", alpha=0.25)
ax.legend(fontsize=7.6, loc="lower right")
fig.tight_layout()
save(fig, "long_horizon_onset_concentration.png")
