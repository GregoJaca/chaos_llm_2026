"""Fit every candidate form to each model's pooled median log-ratio curve."""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import FORMS, fit_form, table_line  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2.npz"))
man = json.load(open(os.path.join(D, "phase2_manifest.json")))

names = list(FORMS)
out = {}
print(f"models: {list(man)}\n")
for model, meta in man.items():
    t = z[model + "__t"].astype(float)
    y = z[model + "__med"].astype(float)
    rows = []
    for nm in names:
        r = fit_form(nm, t, y)
        if r is not None:
            rows.append(r)
    rows.sort(key=lambda r: r["bic"])
    out[model] = dict(meta=meta,
                      fits=[{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                             for k, v in r.items() if k != "pred"} for r in rows])
    print(f"=== {model} ({meta['campaign']}, {meta['n_dirs']} dirs, tmax={meta['tmax']})")
    for r in rows[:8]:
        print("   " + table_line(r))
    print()

json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "fits_median.json"), "w"), indent=1)
print("saved fits_median.json")
