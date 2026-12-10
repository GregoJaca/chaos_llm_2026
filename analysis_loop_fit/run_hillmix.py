"""Distributed-timescale Hill model: L(t)=A * E_{log tau~N(mu,sigma)}[H(t;tau,beta)].

Four parameters (A, beta, mu, sigma).  This replaces the two discrete channels by
a continuous population of amplification timescales, which is the natural
description of a median over trajectories that turn on at different times.
"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))

U = np.linspace(-3.0, 3.0, 17)
W = np.exp(-0.5 * U ** 2)
W /= W.sum()


def mix(p, t):
    A, beta, mu, sigma = p
    tau = np.exp(mu + sigma * U)
    t = np.asarray(t, float)
    H = t[None, :] ** beta / (tau[:, None] ** beta + t[None, :] ** beta)
    return A * (W[:, None] * H).sum(0)


def fit_mix(t, y, nstarts=200, seed=13):
    t = np.asarray(t, float); y = np.asarray(y, float)
    lo = np.array([0.0, 0.05, np.log(0.5), 0.01])
    hi = np.array([50.0, 20.0, np.log(1e6), 4.0])
    rng = np.random.default_rng(seed)
    starts = []
    for A in [0.8 * y[-1], 1.1 * y[-1]]:
        for beta in [0.5, 1.0, 2.0, 5.0]:
            for mu in [np.log(5), np.log(30), np.log(200)]:
                for sig in [0.2, 0.8]:
                    starts.append([max(A, .5), beta, mu, sig])
    for _ in range(nstarts):
        starts.append([rng.uniform(0, 1.2 * y[-1]), 10 ** rng.uniform(-0.7, 0.8),
                       rng.uniform(np.log(1), np.log(2000)), rng.uniform(0.01, 2.0)])
    best = None
    for p0 in starts:
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(lambda p: mix(p, t) - y, p0, bounds=(lo, hi), max_nfev=3000)
        except Exception:
            continue
        rss = float(np.sum((mix(sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    if best is None:
        return None
    rss, sol = best
    n = len(t); k = 5
    r2 = 1 - rss / np.sum((y - y.mean()) ** 2)
    return dict(p=sol.x, r2=r2, bic=n * np.log(max(rss / n, 1e-300)) + k * np.log(n), k=k)


print(f"{'model':<16} {'chosen':>8} {'mix':>8} {'dBIC':>8}  A,beta,tau_med,sigma")
out = {}
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    r = fit_mix(t, y)
    chosen = F[key]["ratio"]
    db = r["bic"] - chosen["bic"]
    out[key] = dict(r2=r["r2"], bic=r["bic"], p=r["p"].tolist())
    print(f"{meta['model']:<16} {chosen['r2']:8.4f} {r['r2']:8.4f} {db:8.1f}  "
          f"A={r['p'][0]:.3g}, beta={r['p'][1]:.3g}, tau_med={np.exp(r['p'][2]):.3g}, sigma={r['p'][3]:.3g}")
json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "fits_hillmix.json"), "w"), indent=1)
print("saved")
