"""Per-model onset structure: where the persistent divergences happen.

For each model/mode, print the fraction diverged, the median onset, and the
most common onset tokens (decision points).  Used for the paper text.
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from horizon import load_ar, load_loop, div_stats
from looputil import TAGS

NAMES = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
         "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
         "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen"]

for name in NAMES:
    tag = TAGS[name]
    for lbl, d in (("AR", load_ar(tag)), ("loop", load_loop(tag))):
        if d is None or d.get("top1_rows") is None:
            continue
        st = div_stats(d["top1_rows"])
        on = st["onset"]
        ok = on >= 0
        if not ok.any():
            print(f"{name:14s} {lbl:4s} 0/{len(on)}")
            continue
        c = Counter(on[ok].tolist()).most_common(4)
        tops = ", ".join(f"t={t}:{n}" for t, n in c)
        print(f"{name:14s} {lbl:4s} {ok.sum():3d}/{len(on):3d} "
              f"med={np.median(on[ok]):5.0f}  top onsets: {tops}")
