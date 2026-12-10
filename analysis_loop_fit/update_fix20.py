"""Replace the two-channel fits by the 4-parameter fixed-sharpness version where BIC favours it."""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from growthwin import growth_window

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))


def H(t, tau, beta):
    t = np.maximum(t, 0)
    return t ** beta / (tau ** beta + t ** beta)


def fit_fix20(t, y, nstarts=250, seed=11):
    t = np.asarray(t, float); y = np.asarray(y, float)
    def f(p, tt): return p[0] * H(tt, p[1], 20.0) + p[2] * H(tt, p[3], 20.0)
    lo = np.array([0, 1e-2, 0, 1e-2]); hi = np.array([50, 1e6, 50, 1e6])
    rng = np.random.default_rng(seed)
    starts = [[0.5 * y[-1], 10, 0.5 * y[-1], 100], [0.5 * y[-1], 5, 0.5 * y[-1], 30],
              [0.6 * y[-1], 50, 0.4 * y[-1], 300], [0.4 * y[-1], 100, 0.6 * y[-1], 10]]
    for _ in range(nstarts):
        starts.append([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                       rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4)])
    best = None
    for p0 in starts:
        p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(lambda p: f(p, t) - y, p0, bounds=(lo, hi), max_nfev=4000)
        except Exception:
            continue
        rss = float(np.sum((f(sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    rss, sol = best
    p = sol.x
    n = len(t); dof = max(n - len(p), 1); s2 = rss / dof
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    r2 = 1 - rss / np.sum((y - y.mean()) ** 2)
    k = len(p) + 1
    return dict(name="hill2_fix20", names=["A1", "tau1", "A2", "tau2"],
                p=p, se=se, r2=r2, bic=n * np.log(max(rss / n, 1e-300)) + k * np.log(n),
                k=k, n=n,
                tex=r"A_1\,H(t;\tau_1,20)+A_2\,H(t;\tau_2,20),\quad H=\frac{t^{20}}{\tau^{20}+t^{20}}")


for model in ["Qwen3-4B", "Phi-4-mini"]:
    key = model + "__L1600"
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    r = fit_fix20(t, y)
    tcut, P, t95 = growth_window(t, y)
    m = t <= tcut
    g = fit_fix20(t[m], y[m], nstarts=120)
    old = F[key]["ratio"]
    F[key]["ratio"] = dict(name=r["name"], names=r["names"], p=r["p"].tolist(),
                           se=r["se"].tolist(), tex=r["tex"], r2=r["r2"], bic=r["bic"],
                           k=r["k"], n=r["n"], r2_growth=g["r2"], tcut=tcut, t95=t95,
                           plateau=P, alternatives=old["alternatives"],
                           growth=dict(name=g["name"], names=g["names"], p=g["p"].tolist(),
                                       se=g["se"].tolist(), tex=g["tex"], r2=g["r2"],
                                       bic=g["bic"], k=g["k"], n=g["n"], tcut=tcut))
    print(f"{model}: fix20 R2={r['r2']:.4f} R2g={g['r2']:.4f} k={r['k']} :: "
          + ", ".join(f"{n}={v:.4g}" for n, v in zip(r["names"], r["p"])))

json.dump(F, open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json"), "w"), indent=1)
print("updated final_fits.json")
