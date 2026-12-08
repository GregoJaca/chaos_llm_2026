"""Radius-ladder campaign: divergence fraction and onset vs r.

Reads results/rsweep/<tag>/p1/m<mult>/{T0/argmax,T1.0/loop,T1.0/replay}/k*/
written by scripts/queue_rsweep_x11.sh and scripts/queue_rsweep_spark.sh,
aggregates the per-chunk npz files, and prints one row per (model, multiplier).

Usage:
    python analysis_update/rsweep.py            # table
    python analysis_update/rsweep.py --json     # also write summary json
"""
import argparse
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(HERE, "results", "rsweep")

MODELS = [
    "ds15", "qwen25", "qwen34", "qwen35", "phi", "mamba", "pythia", "randqwen",
    "ds14", "qwen314", "qwen35_9b", "phi4",
]


def load_chunks(paths):
    """Concatenate direction chunks; keep only the first chunk's reference row."""
    dhs, trs, r = [], [], np.nan
    for i, p in enumerate(sorted(paths)):
        z = np.load(p, allow_pickle=True)
        dhs.append(z["dh"].astype(float))
        if "top1_rows" in z:
            tr = z["top1_rows"]
            trs.append(tr if i == 0 else tr[1:])
        mp = os.path.join(os.path.dirname(p), "meta.json")
        if os.path.exists(mp):
            r = json.load(open(mp)).get("r", r)
    if not dhs:
        return None
    n = min(d.shape[-1] for d in dhs)
    dh = np.concatenate([d[..., :n] for d in dhs], axis=0)
    tr = np.concatenate([t[..., :n] for t in trs], axis=0) if trs else None
    return dict(dh=dh, top1_rows=tr, r=r, dirs=dh.shape[0], T=dh.shape[-1])


def div_stats(tr, sustain=50, frac=0.5):
    B, T = tr.shape
    first = np.full(B - 1, -1, dtype=int)
    sus = np.full(B - 1, -1, dtype=int)
    for k in range(1, B):
        neq = tr[k] != tr[0]
        idx = np.nonzero(neq)[0]
        if idx.size:
            first[k - 1] = int(idx[0])
        w = np.convolve(neq.astype(np.int16), np.ones(sustain, np.int16), "valid")
        hit = np.nonzero(w >= frac * sustain)[0]
        if hit.size:
            sus[k - 1] = int(hit[0])
    onset = np.where(sus >= 0, first, -1)
    return dict(first=first, sustained=sus, onset=onset,
                ham=float((tr[1:] != tr[0]).mean()))


def summarize(d):
    if d is None or d["top1_rows"] is None:
        return None
    st = div_stats(d["top1_rows"])
    on = st["onset"]
    ok = on >= 0
    return dict(r=d["r"], K=d["dirs"], T=d["T"],
                frac=float(ok.mean()),
                med=float(np.median(on[ok])) if ok.any() else float("nan"),
                t0=int((on == 0).sum()), t1=int((on == 1).sum()),
                ham=st["ham"])


def find(tag, mult, sub):
    pat = os.path.join(ROOT, tag, "p1", f"m{mult}", sub, "k*", "softloop.npz")
    return sorted(glob.glob(pat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    out = {}
    print(f"{'model':10s} {'mode':5s} {'m':>3s} {'r':>9s} {'K':>4s} "
          f"{'div%':>6s} {'med':>6s} {'t0':>4s} {'t1':>4s} {'ham':>6s}")
    for tag in MODELS:
        for mode, sub in [("AR", os.path.join("T0", "argmax")),
                          ("loop", os.path.join("T1.0", "loop")),
                          ("repl", os.path.join("T1.0", "replay"))]:
            mults = sorted({int(m.group(1)) for p in glob.glob(
                os.path.join(ROOT, tag, "p1", "m*"))
                if (m := re.search(r"m(\d+)$", p))})
            for mult in mults:
                fs = find(tag, mult, sub)
                if not fs:
                    continue
                s = summarize(load_chunks(fs))
                if s is None:
                    continue
                key = f"{tag}/{mode}/m{mult}"
                out[key] = s
                print(f"{tag:10s} {mode:5s} {mult:3d} {s['r']:9.4g} {s['K']:4d} "
                      f"{100*s['frac']:6.1f} {s['med']:6.0f} {s['t0']:4d} "
                      f"{s['t1']:4d} {s['ham']:6.3f}")
        print()

    if args.json:
        path = os.path.join(ROOT, "summary.json")
        json.dump(out, open(path, "w"), indent=1)
        print("wrote", path)


if __name__ == "__main__":
    main()
