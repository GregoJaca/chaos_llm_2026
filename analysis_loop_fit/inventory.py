"""Inventory every matched loop/replay pair available at T=1, per model and root.

Prints shape, dtype, steps, saved layers, and whether the two files are bit-identical
duplicates of another pair (cheap check on the first rows), so we can decide which
campaign is trustworthy for fitting.
"""
import os
import sys
import glob
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_update"))
from looputil import model_tags, find_dirs, loop_path, replay_path, ROOTS  # noqa

MODELS = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Qwen3.5-9B",
          "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Phi-4", "Mamba-130m",
          "Pythia-410m", "randQwen"]


def digest(z):
    a = np.ascontiguousarray(z["dh"][:, -1, :])
    return hashlib.md5(a.tobytes()).hexdigest()[:10]


for name in MODELS:
    rows = []
    for d in find_dirs(model_tags(name), "T1.0"):
        pl, pr = loop_path(d), replay_path(d)
        if not os.path.exists(pl) or pr is None:
            continue
        try:
            zl, zr = np.load(pl, allow_pickle=True), np.load(pr, allow_pickle=True)
        except Exception as e:
            print("LOADFAIL", d, e)
            continue
        rel = os.path.relpath(d, HERE)
        root = rel.replace("\\", "/").split("/")[1]
        rows.append(dict(root=root, rel=rel, dl=digest(zl), dr=digest(zr),
                         nl=zl["dh"].shape[0], nr=zr["dh"].shape[0],
                         steps=min(zl["dh"].shape[-1], zr["dh"].shape[-1]),
                         layers=zl["dh"].shape[1], dtype=str(zl["dh"].dtype),
                         dtp=str(zr["dh"].dtype)))
    print(f"\n=== {name} ({len(rows)} pairs)")
    for r in sorted(rows, key=lambda r: (r["root"], r["rel"])):
        print(f"  {r['root']:<16} n={r['nl']:>4}/{r['nr']:<4} steps={r['steps']:<5} "
              f"layers={r['layers']} {r['dtype']}/{r['dtp']} id={r['dl']}/{r['dr']}  {r['rel']}")
