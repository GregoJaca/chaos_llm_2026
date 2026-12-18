"""Exploratory calibration fits: initial response and divergence fraction vs r."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from chaos_llm.curvefit import fit_curve


def load_sweep(root):
    rows = []
    for mode in ("ar", "loop"):
        for d in sorted(glob.glob(os.path.join(root, mode, "r*")),
                        key=lambda p: float(os.path.basename(p)[1:])):
            f = os.path.join(d, "softloop.npz")
            if not os.path.exists(f):
                continue
            meta = json.load(open(os.path.join(d, "meta.json")))
            z = np.load(f, allow_pickle=True)
            fl = z["flips"]
            dh = z["dh_read"]
            K, T = fl.shape
            rows.append(dict(
                mode=mode, r=float(meta["r"]), K=K, T=T,
                any=float((fl.sum(1) > 0).mean()),
                win=float(np.mean([_win(fl[k]) for k in range(K)])),
                dh0=float(np.median(dh[:, 0])),
                dh5=float(np.median(dh[:, min(5, T - 1)])),
                dh10=float(np.median(dh[:, min(10, T - 1)])),
                dhend=float(np.median(dh[:, -1])),
                dhmax0=float(dh[:, 0].max()),
            ))
    return rows


def _win(f, win=50, need=25):
    f = np.asarray(f, dtype=bool)
    if not f.any():
        return False
    if f.size < win:
        return bool(f.sum() >= min(need, max(1, int(0.5 * f.size))))
    c = np.concatenate([[0], np.cumsum(f.astype(int))])
    return bool(np.any(c[win:] - c[:-win] >= need))


if __name__ == "__main__":
    roots = sys.argv[1:]
    for root in roots:
        name = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(root))))
        if name in ("p0", ""):
            name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(root))))
        rows = load_sweep(root)
        print("====", name)
        for mode in ("ar", "loop"):
            rr = [x for x in rows if x["mode"] == mode]
            if len(rr) < 5:
                continue
            xs = np.array([x["r"] for x in rr])
            y0 = np.array([x["dh0"] for x in rr])
            y5 = np.array([x["dh5"] for x in rr])
            yw = np.array([x["win"] for x in rr])
            ya = np.array([x["any"] for x in rr])
            if np.all(y0 > 0):
                fs = fit_curve(xs, y0, families=["power", "linear", "power+offset"])
                print(mode, "dh0 vs r:", [(f.name, round(f.r2, 4), round(f.bic, 1),
                                            [round(float(p), 3) for p in f.params][:4]) for f in fs.fits[:3]])
            if y5.min() > 0:
                fs = fit_curve(xs, y5, families=["power", "linear", "power+offset"])
                print(mode, "dh5 vs r:", [(f.name, round(f.r2, 4), [round(float(p), 3) for p in f.params][:3]) for f in fs.fits[:3]])
            print(mode, "win vs r:", list(zip(np.round(xs, 4).tolist(), np.round(yw, 2).tolist())))
            print(mode, "any vs r:", list(zip(np.round(xs, 4).tolist(), np.round(ya, 2).tolist())))
