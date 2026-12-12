"""Reproduce the current saturating fit on the candidate DeepSeek-1.5B datasets."""
import os, json
import numpy as np
from scipy.optimize import curve_fit

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "curves.npz"))


def sat(t, A, tau):
    return A * (1 - np.exp(-t / tau))


def sat1(t, A, tau):
    return A * (1 - np.exp(-(t - 1) / tau))


for key in ["DeepSeek-1.5B|longloop_v3b", "DeepSeek-1.5B|longloop_v4", "DeepSeek-1.5B|longloop"]:
    y = z[key + "__medlr"].astype(float)
    t = np.arange(len(y), dtype=float)
    ok = np.isfinite(y) & (t >= 1)
    print("\n", key, "n=", ok.sum(), "end=", y[-1])
    for fn, p0, bd in [(sat, [5, 30], ([0, .5], [50, 1e5])),
                       (sat1, [5, 30], ([0, .5], [50, 1e5]))]:
        try:
            p, _ = curve_fit(fn, t[ok], y[ok], p0=p0, bounds=bd, maxfev=100000)
            r = y[ok] - fn(t[ok], *p)
            r2 = 1 - np.sum(r ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
            print(f"  {fn.__name__}: A={p[0]:.3f} tau={p[1]:.1f} R2={r2:.4f}")
        except Exception as e:
            print("  fail", fn.__name__, e)
    # ratio-of-medians variant (what pack_loop_loglog uses)
    mc, mr = z[key + "__medc"].astype(float), z[key + "__medr"].astype(float)
    lrm = np.log(np.maximum(mc, 1e-30)) - np.log(np.maximum(mr, 1e-30))
    ok2 = np.isfinite(lrm) & (t >= 1)
    p, _ = curve_fit(sat1, t[ok2], lrm[ok2], p0=[5, 30], bounds=([0, .5], [50, 1e5]), maxfev=100000)
    r = lrm[ok2] - sat1(t[ok2], *p)
    r2 = 1 - np.sum(r ** 2) / np.sum((lrm[ok2] - lrm[ok2].mean()) ** 2)
    print(f"  ratio-of-medians sat1: A={p[0]:.3f} tau={p[1]:.1f} R2={r2:.4f}")
