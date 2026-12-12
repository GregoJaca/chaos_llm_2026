"""Two-channel delayed Hill: L = A1 H(t-t0;tau1,beta) + A2 H(t-t0;tau2,beta).

Tests whether a shared onset removes the early over-prediction of the plain
two-channel fit (Qwen3-4B, Phi-4-mini) and improves the late tail.
"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form  # noqa
from select_fits import fit_hill2  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))


def H(t, tau, beta):
    t = np.maximum(t, 0)
    return t ** beta / (tau ** beta + t ** beta)


def fit2d(t, y, shared_beta=True, nstarts=120, seed=7):
    t = np.asarray(t, float); y = np.asarray(y, float)
    n = len(t)
    if shared_beta:
        def f(p, tt):
            return p[0] * H(tt - p[5], p[1], p[4]) + p[2] * H(tt - p[5], p[3], p[4])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05, -0.9 * t[-1]])
        hi = np.array([50, 1e6, 50, 1e6, 20.0, 0.9 * t[-1]])
        names = ["A1", "tau1", "A2", "tau2", "beta", "t0"]
    else:
        def f(p, tt):
            return p[0] * H(tt - p[6], p[1], p[4]) + p[2] * H(tt - p[6], p[3], p[5])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05, 0.05, -0.9 * t[-1]])
        hi = np.array([50, 1e6, 50, 1e6, 20.0, 20.0, 0.9 * t[-1]])
        names = ["A1", "tau1", "A2", "tau2", "beta1", "beta2", "t0"]
    rng = np.random.default_rng(seed)
    starts = []
    for t0 in [0, 5, 10, 30, 80, 150]:
        for tau1, tau2 in [(3, 100), (10, 300), (30, 1000), (100, 2000)]:
            for beta in ([0.5, 1.0, 2.0, 5.0, 10.0] if shared_beta else [1.0, 4.0]):
                if shared_beta:
                    starts.append(np.array([0.6 * y[-1], tau1, 0.4 * y[-1], tau2, beta, t0]))
                else:
                    starts.append(np.array([0.6 * y[-1], tau1, 0.4 * y[-1], tau2, beta, 2.0, t0]))
    for _ in range(nstarts):
        if shared_beta:
            starts.append(np.array([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0.2, 10), rng.uniform(-0.1, 0.6) * t[-1]]))
        else:
            starts.append(np.array([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0.2, 10), rng.uniform(0.2, 10),
                                    rng.uniform(-0.1, 0.6) * t[-1]]))
    best = None
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(lambda p: f(p, t) - y, p0, bounds=(lo, hi), max_nfev=3000)
        except Exception:
            continue
        rss = float(np.sum((f(sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    if best is None:
        return None
    rss, sol = best
    pred = f(sol.x, t)
    ss = float(np.sum((y - y.mean()) ** 2))
    k = len(sol.x) + 1
    return dict(name="hill2d" if shared_beta else "hill2bd", p=sol.x, r2=1 - rss / ss,
                bic=n * np.log(max(rss / n, 1e-300)) + k * np.log(n), k=k, names=names,
                rss=rss, n=n, pred=pred)


print(f"{'model':<16} {'hill1':>7} {'hill2':>7} {'hill2d':>7} {'hill2bd':>7}  d BIC vs best plain")
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    h1 = fit_form("hill1", t, y, nstarts=40)
    plain2 = fit_hill2(t, y, shared=True, nstarts=40)
    h2 = fit2d(t, y, shared_beta=True, nstarts=60)
    h2b = fit2d(t, y, shared_beta=False, nstarts=40)
    print(f"{meta['model']:<16} {h1['r2']:7.4f} {plain2['r2']:7.4f} {h2['r2']:7.4f} {h2b['r2']:7.4f}  "
          f"dBIC2d={h2['bic']-plain2['bic']:6.1f}  "
          + ", ".join(f"{n}={v:.3g}" for n, v in zip(h2["names"], h2["p"])))
