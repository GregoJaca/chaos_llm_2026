"""Fit the closed-loop response directly: log a_c(t), and a_c-1 in native space."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))
forms = ["hill1", "hill_delay", "weib1", "weib_delay", "exp1", "log1"]

out = {}
for key, meta in man.items():
    t = z[key + "__t"].astype(float)
    ac = z[key + "__medc"].astype(float)
    y = np.log(np.maximum(ac, 1e-30))
    rows = []
    for nm in forms:
        r = fit_form(nm, t, y, nstarts=50)
        if r is not None:
            rows.append(r)
    rows.sort(key=lambda r: r["bic"])
    out[key] = dict(meta=meta, fits=[{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                      for k, v in r.items() if k != "pred"} for r in rows])
    print(f"=== {key} closed loop, log a_c (end={y[-1]:.2f})")
    for r in rows[:4]:
        ps = ", ".join(f"{n}={v:.3g}" for n, v in zip(r["names"], r["p"]))
        print(f"   {r['name']:<12} R2={r['r2']:.4f} BIC={r['bic']:8.1f}  {ps}")
    print()
json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "fits_closed.json"), "w"), indent=1)
print("saved fits_closed.json")
