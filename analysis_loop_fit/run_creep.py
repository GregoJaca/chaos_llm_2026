"""Compare Hill+creep (4 params) with single and two-component Hill."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis_loop_fit"))
from fitforms import fit_form
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))

print(f"{'model':<16} {'hill1':>8} {'creep':>8} {'dBIC':>7}  params")
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    h1 = fit_form("hill1", t, y, nstarts=40)
    hc = fit_form("hill_creep", t, y, nstarts=100)
    print(f"{meta['model']:<16} {h1['r2']:8.4f} {hc['r2']:8.4f} {hc['bic']-h1['bic']:7.1f}  "
          + ", ".join(f"{n}={v:.3g}" for n, v in zip(hc["names"], hc["p"])))
print("\nCLOSED")
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float)
    y = np.log(np.maximum(z[key + "__medc"].astype(float), 1e-30))
    h1 = fit_form("hill1", t, y, nstarts=40)
    hc = fit_form("hill_creep", t, y, nstarts=100)
    print(f"{meta['model']:<16} {h1['r2']:8.4f} {hc['r2']:8.4f} {hc['bic']-h1['bic']:7.1f}  "
          + ", ".join(f"{n}={v:.3g}" for n, v in zip(hc["names"], hc["p"])))
