"""Determine a data-driven growth window (drop the long saturated tail) and refit."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))


def rollmed(y, w=11):
    y = np.asarray(y, float)
    out = y.copy()
    h = w // 2
    for i in range(len(y)):
        a, b = max(0, i - h), min(len(y), i + h + 1)
        out[i] = np.nanmedian(y[a:b])
    return out


def growth_window(t, y):
    """Return t_cut, plateau, t95.  Plateau = median of the last 20% of the
    smoothed curve; t95 = first (sustained) crossing of 0.95*plateau."""
    ys = rollmed(y, 11)
    n = len(ys)
    k = max(int(0.8 * n), n - 20)
    P = float(np.nanmedian(ys[k:]))
    if not np.isfinite(P) or P <= 0:
        return float(t[-1]), P, float(t[-1])
    above = ys >= 0.95 * P
    # sustained: the next 3 samples also above (or end of series)
    t95 = float(t[-1])
    for i in range(n):
        if above[i] and np.all(above[i:min(i + 4, n)]):
            t95 = float(t[i])
            break
    tcut = min(float(t[-1]), max(200.0, 2.0 * t95))
    return tcut, P, t95


print(f"{'model':<16} {'camp':<6} {'P':>6} {'t95':>7} {'tcut':>7} {'npts':>5}")
info = {}
for key, meta in man.items():
    t = z[key + "__t"].astype(float)
    y = z[key + "__med"].astype(float)
    tcut, P, t95 = growth_window(t, y)
    m = t <= tcut
    info[key] = dict(tcut=tcut, P=P, t95=t95, n=int(m.sum()))
    print(f"{key:<24} P={P:6.2f} t95={t95:7.0f} tcut={tcut:7.0f} n={m.sum():4d}")

rows = {}
print("\nHill1 on growth window vs full:")
print(f"{'model':<24} {'R2_growth':>9} {'R2_full':>8} {'BIC_g':>8}  params")
for key, meta in man.items():
    t = z[key + "__t"].astype(float)
    y = z[key + "__med"].astype(float)
    tcut = info[key]["tcut"]
    m = t <= tcut
    rg = fit_form("hill1", t[m], y[m], nstarts=80)
    rf = fit_form("hill1", t, y, nstarts=80)
    hd = fit_form("hill_delay", t[m], y[m], nstarts=80)
    rows[key] = dict(meta=meta, window=info[key],
                     hill1_growth={k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                   for k, v in rg.items() if k != "pred"},
                     hill1_full={k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                 for k, v in rf.items() if k != "pred"},
                     hill_delay_growth={k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                        for k, v in hd.items() if k != "pred"})
    print(f"{key:<24} {rg['r2']:9.4f} {rf['r2']:8.4f} {rg['bic']:8.1f}  "
          f"A={rg['p'][0]:.3g} tau={rg['p'][1]:.3g} beta={rg['p'][2]:.3g}   | delay: "
          f"R2={hd['r2']:.4f} A={hd['p'][0]:.3g} tau={hd['p'][1]:.3g} beta={hd['p'][2]:.3g} t0={hd['p'][3]:.3g}")
json.dump(rows, open(os.path.join(HERE, "analysis_loop_fit", "fits_growth.json"), "w"), indent=1)
print("\nsaved fits_growth.json")
