"""Two-component Hill on the closed-loop log response."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis_loop_fit"))
from run_hill2 import fit2  # reuse
from fitforms import fit_form

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))

print(f"{'model':<16} {'hill1':>8} {'hill2':>8} {'dBIC':>8}  params")
out = {}
for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float)
    y = np.log(np.maximum(z[key + "__medc"].astype(float), 1e-30))
    h1 = fit_form("hill1", t, y, nstarts=40)
    h2 = fit2(t, y, shared=True)
    out[key] = dict(h1=h1["bic"], h2=h2["bic"], p=h2["p"].tolist(), names=h2["names"])
    print(f"{meta['model']:<16} {h1['r2']:8.4f} {h2['r2']:8.4f} {h2['bic']-h1['bic']:8.1f}  "
          + ", ".join(f"{n}={v:.3g}" for n, v in zip(h2["names"], h2["p"])))
json.dump(out, open(os.path.join(HERE, "analysis_loop_fit", "fits_closed_hill2.json"), "w"), indent=1)
print("saved")
