"""Local summary of calibration sweeps (run after pulling results/looped)."""
import glob
import json
import os
import sys

import numpy as np


def window_diverged(f, win=50, need=25):
    f = np.asarray(f, dtype=bool)
    if f.size == 0 or not f.any():
        return False
    if f.size < win:
        return bool(f.sum() >= min(need, max(1, int(0.5 * f.size))))
    c = np.concatenate([[0], np.cumsum(f.astype(int))])
    return bool(np.any(c[win:] - c[:-win] >= need))


def summarize(root, name):
    rows = []
    for mode in ("ar", "loop"):
        dirs = sorted(glob.glob(os.path.join(root, mode, "r*")),
                      key=lambda p: float(os.path.basename(p)[1:]))
        for d in dirs:
            if not os.path.exists(os.path.join(d, "softloop.npz")):
                continue
            j = json.load(open(os.path.join(d, "meta.json")))
            z = np.load(os.path.join(d, "softloop.npz"), allow_pickle=True)
            fl = z["flips"]
            dh = z["dh_read"]
            hn = z["hn_read"]
            T = dh.shape[1]
            anyf = float((fl.sum(1) > 0).mean())
            winf = float(np.mean([window_diverged(fl[k]) for k in range(fl.shape[0])]))
            firsts = [int(np.argmax(fl[k])) for k in range(fl.shape[0]) if fl[k].sum() > 0]
            emb = float(np.linalg.norm(z["e_ref"][0]))
            rows.append(dict(name=name, mode=mode, r=j.get("r"), K=fl.shape[0], T=T,
                             any=anyf, win=winf,
                             medT=float(np.median(firsts)) if firsts else -1.0,
                             dh0_med=float(np.median(dh[:, 0])),
                             dh0_max=float(dh[:, 0].max()),
                             dh10_med=float(np.median(dh[:, min(10, T - 1)])),
                             dh_last_med=float(np.median(dh[:, -1])),
                             hn=float(np.median(hn)), emb=emb, R=int(z["R"])))
    return rows


if __name__ == "__main__":
    roots = sys.argv[1:]
    all_rows = []
    for root in roots:
        name = os.path.basename(os.path.dirname(os.path.dirname(root.rstrip("/\\")))) or root
        all_rows.extend(summarize(root, name))
    print(f"{'model':10s} {'mode':4s} {'r':>8s} {'R':>2s} {'K':>2s} {'T':>4s} "
          f"{'any':>5s} {'win':>5s} {'medT':>6s} {'dh0med':>8s} {'dh0max':>8s} "
          f"{'dh10':>8s} {'dhend':>8s} {'hn':>7s} {'emb':>7s}")
    for x in all_rows:
        print(f"{x['name']:10s} {x['mode']:4s} {float(x['r']):8.4g} {x['R']:2d} {x['K']:2d} {x['T']:4d} "
              f"{x['any']:5.2f} {x['win']:5.2f} {x['medT']:6.0f} {x['dh0_med']:8.2f} {x['dh0_max']:8.2f} "
              f"{x['dh10_med']:8.2f} {x['dh_last_med']:8.2f} {x['hn']:7.1f} {x['emb']:7.1f}")
