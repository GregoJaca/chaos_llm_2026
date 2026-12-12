"""Per-model model selection by BIC (parallel, compact library)."""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form  # noqa
from growthwin import growth_window

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))
KEYS = [k for k, m in man.items() if m["campaign"] == "L1600"]


def H(t, tau, beta):
    t = np.maximum(t, 0)
    return t ** beta / (tau ** beta + t ** beta)


def fit_hill2(t, y, shared=True, nstarts=40, seed=3):
    t = np.asarray(t, float); y = np.asarray(y, float)
    n = len(t)
    if shared:
        def f(p, tt):
            return p[0] * H(tt, p[1], p[4]) + p[2] * H(tt, p[3], p[4])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05]); hi = np.array([50, 1e6, 50, 1e6, 20.0])
        names = ["A1", "tau1", "A2", "tau2", "beta"]
    else:
        def f(p, tt):
            return p[0] * H(tt, p[1], p[4]) + p[2] * H(tt, p[3], p[5])
        lo = np.array([0, 1e-2, 0, 1e-2, 0.05, 0.05]); hi = np.array([50, 1e6, 50, 1e6, 20.0, 20.0])
        names = ["A1", "tau1", "A2", "tau2", "beta1", "beta2"]
    rng = np.random.default_rng(seed)
    starts = []
    for tau1, tau2 in [(3, 100), (10, 300), (30, 1000), (100, 2000), (1, 50), (300, 3000)]:
        for beta in ([0.5, 1.0, 2.0, 4.0, 8.0, 15.0] if shared else [0.5, 2.0, 8.0]):
            if shared:
                starts.append(np.array([0.6 * y[-1], tau1, 0.4 * y[-1], tau2, beta]))
            else:
                starts.append(np.array([0.6 * y[-1], tau1, 0.4 * y[-1], tau2, beta, 2.0]))
    for _ in range(nstarts):
        if shared:
            starts.append(np.array([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0.2, 10)]))
        else:
            starts.append(np.array([rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0, y[-1]), 10 ** rng.uniform(0, 4),
                                    rng.uniform(0.2, 10), rng.uniform(0.2, 10)]))
    best = None
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(lambda p: f(p, t) - y, p0, bounds=(lo, hi),
                                max_nfev=2500, ftol=1e-9, xtol=1e-9)
        except Exception:
            continue
        rss = float(np.sum((f(sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    if best is None:
        return None
    rss, sol = best
    p = sol.x
    dof = max(n - len(p), 1)
    s2 = rss / dof
    try:
        cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
        se = np.sqrt(np.maximum(np.diag(cov), 0))
    except Exception:
        se = np.full(len(p), np.nan)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / ss if ss > 0 else np.nan
    k = len(p) + 1
    bic = n * np.log(max(rss / n, 1e-300)) + k * np.log(n)
    tex = (r"A_1\,H(t;\tau_1,\beta)+A_2\,H(t;\tau_2,\beta),\quad H=\frac{t^\beta}{\tau^\beta+t^\beta}"
           if shared else r"A_1\,H(t;\tau_1,\beta_1)+A_2\,H(t;\tau_2,\beta_2)")
    return dict(name="hill2" if shared else "hill2b", p=p, se=se, rss=rss, r2=r2,
                bic=bic, aic=2 * k + n * np.log(max(rss / n, 1e-300)), n=n, k=k,
                names=names, tex=tex,
                pred=lambda tt: f(p, np.asarray(tt, float)))


CANDIDATES = ["powsat2", "hill1", "hill_creep", "hill2", "hill2b"]


def get_fit(name, t, y):
    if name == "hill2":
        return fit_hill2(t, y, shared=True, nstarts=50)
    if name == "hill2b":
        return fit_hill2(t, y, shared=False, nstarts=25)
    return fit_form(name, t, y, nstarts=50)


def select(t, y):
    rows = [r for r in (get_fit(nm, t, y) for nm in CANDIDATES) if r is not None]
    rows.sort(key=lambda r: r["bic"])
    best = rows[0]
    close = [r for r in rows if r["bic"] - best["bic"] < 2.0]
    return min(close, key=lambda r: r["k"]), rows


def worker(key):
    meta = man[key]
    t = z[key + "__t"].astype(float)
    y = z[key + "__med"].astype(float)
    ac = z[key + "__medc"].astype(float)
    lc = np.log(np.maximum(ac, 1e-30))
    tcut, P, t95 = growth_window(t, y)
    m = t <= tcut
    chosen_r, rows_r = select(t, y)
    chosen_c, rows_c = select(t, lc)
    if chosen_r["name"] in ("hill2", "hill2b"):
        g = fit_hill2(t[m], y[m], shared=(chosen_r["name"] == "hill2"), nstarts=20)
    else:
        g = fit_form(chosen_r["name"], t[m], y[m], nstarts=30)
    if chosen_c["name"] in ("hill2", "hill2b"):
        gc = fit_hill2(t[m], lc[m], shared=(chosen_c["name"] == "hill2"), nstarts=20)
    else:
        gc = fit_form(chosen_c["name"], t[m], lc[m], nstarts=30)
    rec = dict(
        model=meta["model"], meta=meta,
        ratio=dict(name=chosen_r["name"], names=chosen_r["names"], p=chosen_r["p"].tolist(),
                   se=chosen_r["se"].tolist(), tex=chosen_r["tex"], r2=chosen_r["r2"],
                   bic=chosen_r["bic"], k=chosen_r["k"], n=chosen_r["n"],
                   r2_growth=g["r2"], tcut=tcut, t95=t95, plateau=P,
                   alternatives=[(r["name"], r["r2"], r["bic"]) for r in rows_r[:5]]),
        closed=dict(name=chosen_c["name"], names=chosen_c["names"], p=chosen_c["p"].tolist(),
                    se=chosen_c["se"].tolist(), tex=chosen_c["tex"], r2=chosen_c["r2"],
                    bic=chosen_c["bic"], k=chosen_c["k"], n=chosen_c["n"],
                    r2_growth=gc["r2"],
                    alternatives=[(r["name"], r["r2"], r["bic"]) for r in rows_c[:5]]),
    )
    return key, rec


if __name__ == "__main__":
    with Pool(min(12, os.cpu_count() or 4)) as pool:
        results = pool.map(worker, KEYS)
    out = dict(results)
    for key, rec in results:
        r, c = rec["ratio"], rec["closed"]
        print(f"{rec['model']:<16} ratio={r['name']:<9} R2={r['r2']:.4f} R2g={r['r2_growth']:.4f} "
              f"k={r['k']:<2} | closed={c['name']:<9} R2={c['r2']:.4f} R2g={c['r2_growth']:.4f} k={c['k']}")
    json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json"), "w"), indent=1)
    print("saved final_fits.json")
