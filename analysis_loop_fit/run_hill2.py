"""Two-component Hill fits: L = A1 H(t;tau1,beta) + A2 H(t;tau2,beta).

Shared shape beta (5 params) and independent betas (6 params).  Used only to
test whether a second amplification channel is genuinely needed.
"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))


def H(t, tau, beta):
    return t ** beta / (tau ** beta + t ** beta)


def make(shared_beta=True):
    if shared_beta:
        def f(p, t):
            return p[0] * H(t, p[1], p[4]) + p[2] * H(t, p[3], p[4])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05])
        hi = np.array([50, 1e6, 50, 1e6, 20.0])
        names = ["A1", "tau1", "A2", "tau2", "beta"]
    else:
        def f(p, t):
            return p[0] * H(t, p[1], p[4]) + p[2] * H(t, p[3], p[5])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05, 0.05])
        hi = np.array([50, 1e6, 50, 1e6, 20.0, 20.0])
        names = ["A1", "tau1", "A2", "tau2", "beta1", "beta2"]
    return f, lo, hi, names


def fit2(t, y, shared=True, nstarts=250, seed=1):
    f, lo, hi, names = make(shared)
    t = np.asarray(t, float); y = np.asarray(y, float)
    n = len(t)
    rng = np.random.default_rng(seed)
    starts = []
    # physics starts: a fast and a slow component
    for tau1, tau2 in [(3, 100), (10, 300), (30, 1000), (100, 2000), (1, 50)]:
        for beta in ([0.5, 1.0, 2.0, 4.0, 8.0] if shared else [0.5, 2.0]):
            if shared:
                p = np.array([0.5 * y[-1], tau1, 0.5 * y[-1], tau2, beta])
            else:
                p = np.array([0.5 * y[-1], tau1, 0.5 * y[-1], tau2, beta, 2.0])
            starts.append(p)
    for _ in range(nstarts):
        if shared:
            p = np.array([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                          rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                          rng.uniform(0.2, 10)])
        else:
            p = np.array([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                          rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                          rng.uniform(0.2, 10), rng.uniform(0.2, 10)])
        starts.append(p)
    best = None
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(lambda p: f(p, t) - y, p0, bounds=(lo, hi), max_nfev=6000)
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
    r2 = 1 - rss / ss
    k = len(sol.x) + 1
    bic = n * np.log(max(rss / n, 1e-300)) + k * np.log(n)
    return dict(names=names, p=sol.x, r2=r2, bic=bic, k=k, n=n, rss=rss)


print("RATIO: single Hill vs two-component Hill")
print(f"{'model':<16} {'hill1':>8} {'hill2':>8} {'dBIC':>8} {'hill2b':>8} {'dBIC':>8}")
out = {}
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    from fitforms import fit_form
    h1 = fit_form("hill1", t, y, nstarts=40)
    h2 = fit2(t, y, shared=True)
    h2b = fit2(t, y, shared=False, nstarts=150)
    out[key] = dict(h1=h1["bic"], h2=h2["bic"], h2b=h2b["bic"],
                    p2=h2["p"].tolist(), names2=h2["names"],
                    p2b=h2b["p"].tolist(), names2b=h2b["names"])
    print(f"{meta['model']:<16} {h1['r2']:8.4f} {h2['r2']:8.4f} {h2['bic']-h1['bic']:8.1f} "
          f"{h2b['r2']:8.4f} {h2b['bic']-h1['bic']:8.1f}")
    print(f"    shared: " + ", ".join(f"{n}={v:.3g}" for n, v in zip(h2["names"], h2["p"])))
json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "fits_hill2.json"), "w"), indent=1)
print("saved")
