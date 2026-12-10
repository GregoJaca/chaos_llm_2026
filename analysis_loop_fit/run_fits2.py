"""Fit candidate forms to the L1600 all-prompt pooled curves (primary dataset)."""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import FORMS, fit_form, table_line  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))
keys = [k for k, m in man.items() if m["campaign"] == "L1600"]
keys.sort(key=lambda k: man[k]["model"])

out = {}
for key in keys:
    name = man[key]["model"]
    t = z[key + "__t"].astype(float)
    y = z[key + "__med"].astype(float)
    rows = []
    for nm in FORMS:
        r = fit_form(nm, t, y)
        if r is not None:
            rows.append(r)
    rows.sort(key=lambda r: r["bic"])
    out[key] = dict(meta=man[key],
                    fits=[{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in r.items() if k != "pred"} for r in rows])
    print(f"=== {name} ({man[key]['n_dirs']} dirs, {len(man[key]['prompts'])} prompts)")
    for r in rows[:7]:
        print("   " + table_line(r))
    print()

json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "fits_l1600.json"), "w"), indent=1)
print("saved fits_l1600.json")
