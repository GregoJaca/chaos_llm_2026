"""Targeted two-channel fits with physically sensible starts for the staircase models."""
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


def fit(t, y, starts, shared=True):
    t = np.asarray(t, float); y = np.asarray(y, float)
    if shared:
        def f(p, tt): return p[0] * H(tt, p[1], p[4]) + p[2] * H(tt, p[3], p[4])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05]); hi = np.array([50, 1e6, 50, 1e6, 20.0])
    else:
        def f(p, tt): return p[0] * H(tt, p[1], p[4]) + p[2] * H(tt, p[3], p[5])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05, 0.05]); hi = np.array([50, 1e6, 50, 1e6, 20.0, 20.0])
    best = None
    for p0 in starts:
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        sol = least_squares(lambda p: f(p, t) - y, p0, bounds=(lo, hi), max_nfev=5000)
        rss = float(np.sum((f(sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    rss, sol = best
    r2 = 1 - rss / np.sum((y - y.mean()) ** 2)
    k = len(sol.x) + 1
    return sol.x, r2, len(t) * np.log(rss / len(t)) + k * np.log(len(t))


for model in ["Qwen3-4B", "Phi-4-mini", "DeepSeek-14B", "Pythia-410m", "DeepSeek-1.5B"]:
    key = model + "__L1600"
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    print("\n", model)
    # plain
    starts = []
    for A1, t1, A2, t2, b in [(2, 8, 4, 25, 8), (2, 10, 4, 30, 5), (1, 5, 5, 30, 10),
                               (2.5, 9, 3, 30, 6), (1.8, 7, 4, 20, 4),
                               (0.6*y[-1], 10, 0.4*y[-1], 100, 4)]:
        starts.append([A1, t1, A2, t2, b])
    p, r2, bic = fit(t, y, starts, shared=True)
    print(f"  hill2 manual: R2={r2:.4f} BIC={bic:.1f} " + ", ".join(f"{v:.3g}" for v in p))
    p, r2, bic = fit(t, y, starts + [[1, 5, 5, 30, 2, 10]], shared=False)
    print(f"  hill2b manual: R2={r2:.4f} BIC={bic:.1f} " + ", ".join(f"{v:.3g}" for v in p))
