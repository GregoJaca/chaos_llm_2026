"""Add the growth-window fit parameters to final_fits.json (fast, reuses chosen forms)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis_loop_fit"))
from fitforms import fit_form
from select_fits import fit_hill2
from growthwin import growth_window

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))

for key, rec in F.items():
    t = z[key + "__t"].astype(float)
    y = z[key + "__med"].astype(float)
    lc = np.log(np.maximum(z[key + "__medc"].astype(float), 1e-30))
    tcut, P, t95 = growth_window(t, y)
    m = t <= tcut
    for which, yy in (("ratio", y), ("closed", lc)):
        r = rec[which]
        if r["name"] in ("hill2", "hill2b"):
            g = fit_hill2(t[m], yy[m], shared=(r["name"] == "hill2"), nstarts=25)
        else:
            g = fit_form(r["name"], t[m], yy[m], nstarts=60)
        r["growth"] = dict(name=r["name"], names=g["names"], p=g["p"].tolist(),
                           se=g["se"].tolist(), tex=g["tex"], r2=g["r2"],
                           bic=g["bic"], k=g["k"], n=g["n"], tcut=tcut)
    rec["ratio"]["tcut"] = tcut
    print(f"{rec['model']:<16} growth R2={rec['ratio']['growth']['r2']:.4f} tcut={tcut:.0f}")

json.dump(F, open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json"), "w"), indent=1)
print("updated final_fits.json")
