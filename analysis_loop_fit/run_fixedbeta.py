"""Reduced two-channel models with the Hill exponent fixed (removes beta/tau degeneracy)."""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))


def H(t, tau, beta):
    t = np.maximum(t, 0)
    return t ** beta / (tau ** beta + t ** beta)


def fit_fixb(t, y, beta, nstarts=120, seed=5):
    t = np.asarray(t, float); y = np.asarray(y, float)
    def f(p, tt): return p[0] * H(tt, p[1], beta) + p[2] * H(tt, p[3], beta)
    lo = np.array([0, 1e-2, 0, 1e-2]); hi = np.array([50, 1e6, 50, 1e6])
    rng = np.random.default_rng(seed)
    starts = [[0.6 * y[-1], 10, 0.4 * y[-1], 100], [0.5 * y[-1], 5, 0.5 * y[-1], 30],
              [0.5 * y[-1], 50, 0.5 * y[-1], 300]]
    for _ in range(nstarts):
        starts.append([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                       rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4)])
    best = None
    for p0 in starts:
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(lambda p: f(p, t) - y, p0, bounds=(lo, hi), max_nfev=3000)
        except Exception:
            continue
        rss = float(np.sum((f(sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    rss, sol = best
    n = len(t); k = 5
    r2 = 1 - rss / np.sum((y - y.mean()) ** 2)
    return dict(r2=r2, bic=n * np.log(max(rss / n, 1e-300)) + k * np.log(n), p=sol.x, k=k)


F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
print(f"{'model':<16} {'chosen':>8} {'fix20':>8} {'fix10':>8} {'dBIC20':>8}  p20")
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    r20 = fit_fixb(t, y, 20.0)
    r10 = fit_fixb(t, y, 10.0)
    chosen = F[key]["ratio"]
    print(f"{meta['model']:<16} {chosen['r2']:8.4f} {r20['r2']:8.4f} {r10['r2']:8.4f} "
          f"{r20['bic']-chosen['bic']:8.1f}  " + ", ".join(f"{v:.3g}" for v in r20["p"]))
