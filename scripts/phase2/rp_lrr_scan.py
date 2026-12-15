#!/usr/bin/env python3
"""Compute long-range recurrence stats for every rendered RP.

Uses the cached hidden states produced by phase2_all_make.py, so no model
replay is needed.  For each RP we rebuild the exact RR=0.05 quantile RP and
measure how much of it lies away from the main diagonal.

    python3 lrr_scan.py --host x11
    ~/LLM/venv5/bin/python lrr_scan.py --host spark
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.expanduser("~/LLM")
FIG = os.path.join(ROOT, "rp_phase2_all_2026-12-15", "figures")
CACHE = os.path.join(ROOT, "rp_phase2_all_cache")
RR = 0.05
THEILER = 1
FAR_FRAC = 0.05  # lags farther than 5% of N count as long-range


def parse_name(name):
    stem = name[:-4]
    parts = stem.split("__")
    model, p, temp, mode, n, layer = parts
    temp = temp.lstrip("T")
    return model, p, temp, mode, int(n.lstrip("N")), int(layer.lstrip("L"))


def cache_paths(model, p, temp, mode, n):
    runid = f"{model}__{p}__T{temp}__{mode}__N{n}"
    return [os.path.join(CACHE, runid + ".npz"),
            os.path.join(CACHE, runid.replace(f"__T{temp}__", f"__TT{temp}__") + ".npz")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="x11")
    ap.add_argument("--patterns", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.patterns:
        files = []
        for pat in args.patterns:
            files.extend(sorted(glob.glob(os.path.join(FIG, pat))))
    else:
        files = sorted(glob.glob(os.path.join(FIG, "*.png")))
    if args.limit:
        files = files[: args.limit]
    print(f"{args.host}: {len(files)} RPs", flush=True)

    out = os.path.join(ROOT, f"lrr_{args.host}.csv")
    rows = []
    triu_cache = {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for idx, path in enumerate(files, 1):
        name = os.path.basename(path)
        model, p, temp, mode, n, layer = parse_name(name)
        cands = cache_paths(model, p, temp, mode, n)
        cp = next((c for c in cands if os.path.isfile(c)), None)
        if cp is None:
            print("  MISSING cache", name, flush=True)
            continue
        with np.load(cp) as z:
            h = z[f"h_{layer:03d}"].astype(np.float32)
        X = torch.as_tensor(h, device=dev)
        Xn = torch.nn.functional.normalize(X, dim=1, eps=1e-12)
        sim = Xn @ Xn.T
        sim.clamp_(-1.0, 1.0)
        D = (1.0 - sim).cpu().numpy()
        del X, Xn, sim
        D = D.astype(np.float32, copy=False)
        np.fill_diagonal(D, 0.0)

        if n not in triu_cache:
            triu_cache[n] = np.triu_indices(n, THEILER)
        iu = triu_cache[n]
        vals = D[iu]
        eps = float(np.quantile(vals, RR))
        rec = vals <= eps
        total_rec = int(rec.sum())
        d = iu[1] - iu[0]
        far = d > max(10, int(round(FAR_FRAC * n)))
        far_pairs = int(far.sum())
        far_rec = int((rec & far).sum())
        rows.append(dict(
            host=args.host, png=name, model=model, prompt=p, temp=temp, mode=mode,
            steps=n, layer=layer, n=n, rr=round(float(rec.mean()), 6),
            eps=round(eps, 6), far_rr=round(far_rec / max(1, far_pairs), 6),
            far_share=round(far_rec / max(1, total_rec), 6),
            far_rec=far_rec, total_rec=total_rec,
        ))
        if idx % 20 == 0 or idx == len(files):
            print(f"  {idx}/{len(files)} {name} far_share={rows[-1]['far_share']:.3f}", flush=True)

    fields = list(rows[0].keys()) if rows else []
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), flush=True)


if __name__ == "__main__":
    main()
