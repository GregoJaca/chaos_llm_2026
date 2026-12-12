"""Candidate functional forms for the loop/replay log-ratio L(t)=log(a_c/a_r).

All forms enforce L(0)=0 unless their name ends in _off (free offset) or
_delay (free onset t0).  t is token time (1,9,17,...).
"""
import numpy as np
from scipy.optimize import least_squares


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


FORMS = {
    # --- current paper form
    "exp0": dict(
        names=["A", "tau"], n=2,
        f=lambda p, t: p[0] * (1 - np.exp(-t / p[1])),
        p0=lambda t, y: [max(y[-1], .5), max(t[-1] / 4, 10)],
        lo=lambda t, y: [0, 1e-3], hi=lambda t, y: [50, 1e6],
        tex=r"A\,(1-e^{-t/\tau})"),
    "exp1": dict(
        names=["A", "tau"], n=2,
        f=lambda p, t: p[0] * (1 - np.exp(-(t - 1) / p[1])),
        p0=lambda t, y: [max(y[-1], .5), max(t[-1] / 4, 10)],
        lo=lambda t, y: [0, 1e-3], hi=lambda t, y: [50, 1e6],
        tex=r"A\,(1-e^{-(t-1)/\tau})"),

    # --- Weibull / stretched exponential
    "weib0": dict(
        names=["A", "tau", "beta"], n=3,
        f=lambda p, t: p[0] * (1 - np.exp(-(t / p[1]) ** p[2])),
        p0=lambda t, y: [max(y[-1], .5), max(t[-1] / 5, 10), 1.0],
        lo=lambda t, y: [0, 1e-3, 0.05], hi=lambda t, y: [50, 1e6, 10],
        tex=r"A\,(1-e^{-(t/\tau)^\beta})"),
    "weib1": dict(
        names=["A", "tau", "beta"], n=3,
        f=lambda p, t: p[0] * (1 - np.exp(-((t - 1) / p[1]) ** p[2])),
        p0=lambda t, y: [max(y[-1], .5), max(t[-1] / 5, 10), 1.0],
        lo=lambda t, y: [0, 1e-3, 0.05], hi=lambda t, y: [50, 1e6, 10],
        tex=r"A\,(1-e^{-((t-1)/\tau)^\beta})"),
    "weib_delay": dict(
        names=["A", "tau", "beta", "t0"], n=4,
        f=lambda p, t: p[0] * (1 - np.exp(-(np.maximum(t - p[3], 0) / p[1]) ** p[2])),
        p0=lambda t, y: [max(y[-1], .5), max(t[-1] / 5, 10), 1.5, 1.0],
        lo=lambda t, y: [0, 1e-3, 0.05, -0.9 * t[-1]], hi=lambda t, y: [50, 1e6, 10, 0.95 * t[-1]],
        tex=r"A\,(1-e^{-((t-t_0)/\tau)^\beta})"),

    # --- Hill / log-logistic in time
    "hill0": dict(
        names=["A", "tau", "beta"], n=3,
        f=lambda p, t: p[0] * t ** p[2] / (p[1] ** p[2] + t ** p[2]),
        p0=lambda t, y: [max(y[-1] * 1.1, .5), max(t[-1] / 5, 10), 1.5],
        lo=lambda t, y: [0, 1e-3, 0.05], hi=lambda t, y: [50, 1e6, 15],
        tex=r"A\,t^\beta/(\tau^\beta+t^\beta)"),
    "hill1": dict(
        names=["A", "tau", "beta"], n=3,
        f=lambda p, t: p[0] * (t - 1) ** p[2] / (p[1] ** p[2] + (t - 1) ** p[2]),
        p0=lambda t, y: [max(y[-1] * 1.1, .5), max(t[-1] / 5, 10), 1.5],
        lo=lambda t, y: [0, 1e-3, 0.05], hi=lambda t, y: [50, 1e6, 15],
        tex=r"A\,(t-1)^\beta/(\tau^\beta+(t-1)^\beta)"),
    "hill_delay": dict(
        names=["A", "tau", "beta", "t0"], n=4,
        f=lambda p, t: p[0] * np.maximum(t - p[3], 0) ** p[2] /
        (p[1] ** p[2] + np.maximum(t - p[3], 0) ** p[2]),
        p0=lambda t, y: [max(y[-1] * 1.1, .5), max(t[-1] / 5, 10), 2.0, 1.0],
        lo=lambda t, y: [0, 1e-3, 0.05, -0.9 * t[-1]], hi=lambda t, y: [50, 1e6, 15, 0.95 * t[-1]],
        tex=r"A\,(t-t_0)^\beta/(\tau^\beta+(t-t_0)^\beta)"),
    "hill_off": dict(
        names=["L0", "A", "tau", "beta"], n=4,
        f=lambda p, t: p[0] + (p[1] - p[0]) * (t - 1) ** p[3] /
        (p[2] ** p[3] + (t - 1) ** p[3]),
        p0=lambda t, y: [min(y[0], 0), max(y[-1] * 1.1, .5), max(t[-1] / 5, 10), 1.5],
        lo=lambda t, y: [-20, -10, 1e-3, 0.05], hi=lambda t, y: [20, 50, 1e6, 15],
        tex=r"L_0+(A-L_0)\,(t-1)^\beta/(\tau^\beta+(t-1)^\beta)"),

    # --- logistic in log time (same shape family as Hill, sigmoid convention)
    "logistic_shift": dict(
        names=["A", "t0", "tau"], n=3,
        f=lambda p, t: p[0] * (_sig((t - p[1]) / p[2]) - _sig((1 - p[1]) / p[2])) /
        (1 - _sig((1 - p[1]) / p[2])),
        p0=lambda t, y: [max(y[-1] * 1.1, .5), np.log10(max(t[-1] / 5, 10)), max(t[-1] / 10, 5)],
        lo=lambda t, y: [0, -1e5, 1e-2], hi=lambda t, y: [50, 1e5, 1e5],
        tex=r"A\,\frac{\sigma((t-t_0)/\tau)-\sigma((1-t_0)/\tau)}{1-\sigma((1-t_0)/\tau)}"),

    # --- hyperbolic Hill with fixed exponent 1 (2 parameters)
    "hill_fix1": dict(
        names=["A", "tau"], n=2,
        f=lambda p, t: p[0] * (t - 1) / (p[1] + (t - 1)),
        p0=lambda t, y: [max(y[-1] * 1.1, .5), max(t[-1] / 5, 10)],
        lo=lambda t, y: [0, 1e-3], hi=lambda t, y: [50, 1e6],
        tex=r"A\,(t-1)/(\tau+t-1)"),

    # --- saturating power law (feedback gain decays as a power law)
    "powsat2": dict(
        names=["A", "beta"], n=2,
        f=lambda p, t: p[0] * (1 - t ** (-p[1])),
        p0=lambda t, y: [max(y[-1] * 1.05, .5), 0.5],
        lo=lambda t, y: [0, 0.01], hi=lambda t, y: [50, 10],
        tex=r"A\,(1-t^{-\beta})"),
    "powsat3": dict(
        names=["A", "t0", "beta"], n=3,
        f=lambda p, t: p[0] * (1 - (p[1] / t) ** p[2]),
        p0=lambda t, y: [max(y[-1] * 1.05, .5), 1.0, 0.5],
        lo=lambda t, y: [0, 1e-3, 0.01], hi=lambda t, y: [50, 1e5, 10],
        tex=r"A\,(1-(t_0/t)^\beta)"),
    "powsat_off": dict(
        names=["L0", "A", "t0", "beta"], n=4,
        f=lambda p, t: p[0] + p[1] * (1 - (p[2] / t) ** p[3]),
        p0=lambda t, y: [min(y[0], 0), max(y[-1] * 1.05, .5), 1.0, 0.5],
        lo=lambda t, y: [-20, 0, 1e-3, 0.01], hi=lambda t, y: [20, 50, 1e5, 10],
        tex=r"L_0+A\,(1-(t_0/t)^\beta)"),

    # --- power laws
    "power1": dict(
        names=["A", "beta"], n=2,
        f=lambda p, t: p[0] * (t - 1) ** p[1],
        p0=lambda t, y: [max(y[-1] / max(t[-1], 1) ** 1.5, 1e-4), 1.5],
        lo=lambda t, y: [0, 0.01], hi=lambda t, y: [50, 10],
        tex=r"A\,(t-1)^\beta"),
    "power_off": dict(
        names=["L0", "A", "beta"], n=3,
        f=lambda p, t: p[0] + p[1] * t ** p[2],
        p0=lambda t, y: [min(y[0], 0), max(y[-1] / max(t[-1], 1) ** 1.5, 1e-4), 1.5],
        lo=lambda t, y: [-20, 0, 0.01], hi=lambda t, y: [20, 50, 10],
        tex=r"L_0+A\,t^\beta"),

    # --- rise then slow decay (non-monotone median curves)
    "rise_decay": dict(
        names=["c", "A", "t1", "t2"], n=4,
        f=lambda p, t: p[0] + p[1] * (1 - np.exp(-t / p[2])) * np.exp(-t / p[3]),
        p0=lambda t, y: [min(y[-1], 0), max(np.max(y) - min(y[-1], 0), .5),
                         max(t[-1] / 20, 5), max(t[-1] * 2, 100)],
        lo=lambda t, y: [-20, 0, 1e-3, 1e-1], hi=lambda t, y: [20, 100, 1e6, 1e8],
        tex=r"c+A\,(1-e^{-t/t_1})\,e^{-t/t_2}"),

    # --- logarithmic growth
    "log1": dict(
        names=["A", "tau"], n=2,
        f=lambda p, t: p[0] * np.log1p((t - 1) / p[1]),
        p0=lambda t, y: [max(y[-1], .5), max(t[-1] / 5, 10)],
        lo=lambda t, y: [0, 1e-3], hi=lambda t, y: [50, 1e6],
        tex=r"A\,\ln(1+(t-1)/\tau)"),

    # --- Hill saturation + linear creep (slow second channel)
    "hill_creep": dict(
        names=["A", "tau", "beta", "lam"], n=4,
        f=lambda p, t: p[0] * (t - 1) ** p[2] / (p[1] ** p[2] + (t - 1) ** p[2])
        + p[3] * (t - 1),
        p0=lambda t, y: [max(y[-1] * .8, .5), max(t[-1] / 20, 10), 1.5, max(y[-1] / t[-1], 1e-5)],
        lo=lambda t, y: [0, 1e-3, 0.05, 0], hi=lambda t, y: [50, 1e6, 15, 1],
        tex=r"A\,(t-1)^\beta/(\tau^\beta+(t-1)^\beta)+\lambda(t-1)"),

    # --- exponential saturation + linear creep
    "exp_creep": dict(
        names=["A", "tau", "lam"], n=3,
        f=lambda p, t: p[0] * (1 - np.exp(-(t - 1) / p[1])) + p[2] * (t - 1),
        p0=lambda t, y: [max(y[-1] * .7, .5), max(t[-1] / 10, 10), max(y[-1] / t[-1], 1e-5)],
        lo=lambda t, y: [0, 1e-3, 0], hi=lambda t, y: [50, 1e6, 1],
        tex=r"A\,(1-e^{-(t-1)/\tau})+\lambda\,(t-1)"),
}

# broad starting grid to make the multi-start robust
GRID = {
    "tau": [1, 3, 10, 30, 100, 300, 1000, 3000, 1e4],
    "beta": [0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0],
    "t0": [-500, -100, 0, 50, 100, 200, 400, 800],
    "L0": [-3, -1, 0, 1],
}


def fit_form(name, t, y, nstarts=80, loss="linear"):
    """Least-squares fit of one form; returns dict with params/se/r2/bic."""
    spec = FORMS[name]
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(t)
    lo = np.asarray(spec["lo"](t, y), float)
    hi = np.asarray(spec["hi"](t, y), float)
    rng = np.random.default_rng(0)
    starts = [np.asarray(spec["p0"](t, y), float)]
    # jitter around the physics start + grid over the shape parameters
    for _ in range(nstarts):
        p = np.asarray(spec["p0"](t, y), float).copy()
        for j, nm in enumerate(spec["names"]):
            if nm in GRID:
                p[j] = GRID[nm][rng.integers(len(GRID[nm]))]
            elif nm in ("A",):
                p[j] *= np.exp(rng.normal(0, 0.7))
        starts.append(p)
    best = None
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-9 * (hi - lo + 1), hi - 1e-9 * (hi - lo + 1))
        try:
            sol = least_squares(lambda p: spec["f"](p, t) - y, p0,
                                bounds=(lo, hi), max_nfev=8000, method="trf",
                                loss=loss, f_scale=max(np.std(y), 1e-3))
        except Exception:
            continue
        rss = float(np.sum((spec["f"](sol.x, t) - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, sol)
    if best is None:
        return None
    rss, sol = best
    p = sol.x
    f = spec["f"](p, t)
    # parameter standard errors
    J = sol.jac
    dof = max(n - len(p), 1)
    s2 = rss / dof
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        se = np.sqrt(np.maximum(np.diag(cov), 0))
    except Exception:
        se = np.full(len(p), np.nan)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / ss if ss > 0 else np.nan
    k = len(p) + 1
    bic = n * np.log(max(rss / n, 1e-300)) + k * np.log(n)
    aic = 2 * k + n * np.log(max(rss / n, 1e-300))
    return dict(name=name, p=p, se=se, rss=rss, r2=r2, bic=bic, aic=aic,
                n=n, k=k, names=spec["names"], tex=spec["tex"],
                pred=lambda tt: spec["f"](p, np.asarray(tt, float)))


def table_line(r):
    ps = ", ".join(f"{nm}={v:.4g}±{s:.2g}" for nm, v, s in zip(r["names"], r["p"], r["se"]))
    return f"{r['name']:<15} R2={r['r2']:.5f}  BIC={r['bic']:8.1f}  {ps}"
