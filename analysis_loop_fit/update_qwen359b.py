"""Use the rise-then-slow-decay form for the non-monotone Qwen3.5-9B ratio curve."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form
from growthwin import growth_window

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
key = "Qwen3.5-9B__L1600"
t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
r = fit_form("rise_decay", t, y, nstarts=200)
tcut, P, t95 = growth_window(t, y)
m = t <= tcut
g = fit_form("rise_decay", t[m], y[m], nstarts=100)
old = F[key]["ratio"]
F[key]["ratio"] = dict(name=r["name"], names=r["names"], p=r["p"].tolist(), se=r["se"].tolist(),
                       tex=r["tex"], r2=r["r2"], bic=r["bic"], k=r["k"], n=r["n"],
                       r2_growth=g["r2"], tcut=tcut, t95=t95, plateau=P,
                       alternatives=old["alternatives"],
                       growth=dict(name=g["name"], names=g["names"], p=g["p"].tolist(),
                                   se=g["se"].tolist(), tex=g["tex"], r2=g["r2"],
                                   bic=g["bic"], k=g["k"], n=g["n"], tcut=tcut))
json.dump(F, open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json"), "w"), indent=1)
print("rise_decay R2", r["r2"], "R2g", g["r2"], "params", np.round(r["p"], 4))
