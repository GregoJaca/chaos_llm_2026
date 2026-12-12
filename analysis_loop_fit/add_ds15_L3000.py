"""Fit the long-horizon (3000-token) DeepSeek-1.5B curve and add it to final_fits.json."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from select_fits import select, fit_hill2  # noqa
from fitforms import fit_form
from growthwin import growth_window

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))

key = "DeepSeek-1.5B__L3000"
t = z[key + "__t"].astype(float)
y = z[key + "__med"].astype(float)
lc = np.log(np.maximum(z[key + "__medc"].astype(float), 1e-30))
tcut, P, t95 = growth_window(t, y)
m = t <= tcut
chosen_r, rows_r = select(t, y)
chosen_c, rows_c = select(t, lc)
g = (fit_hill2(t[m], y[m], shared=(chosen_r["name"] == "hill2"), nstarts=25)
     if chosen_r["name"] in ("hill2", "hill2b") else
     fit_form(chosen_r["name"], t[m], y[m], nstarts=60))
gc = (fit_hill2(t[m], lc[m], shared=(chosen_c["name"] == "hill2"), nstarts=25)
      if chosen_c["name"] in ("hill2", "hill2b") else
      fit_form(chosen_c["name"], t[m], lc[m], nstarts=60))
rec = dict(model="DeepSeek-1.5B", meta=man[key],
           ratio=dict(name=chosen_r["name"], names=chosen_r["names"], p=chosen_r["p"].tolist(),
                      se=chosen_r["se"].tolist(), tex=chosen_r["tex"], r2=chosen_r["r2"],
                      bic=chosen_r["bic"], k=chosen_r["k"], n=chosen_r["n"],
                      r2_growth=g["r2"], tcut=tcut, t95=t95, plateau=P,
                      alternatives=[(r["name"], r["r2"], r["bic"]) for r in rows_r[:5]],
                      growth=dict(name=g["name"], names=g["names"], p=g["p"].tolist(),
                                  se=g["se"].tolist(), tex=g["tex"], r2=g["r2"],
                                  bic=g["bic"], k=g["k"], n=g["n"], tcut=tcut)),
           closed=dict(name=chosen_c["name"], names=chosen_c["names"], p=chosen_c["p"].tolist(),
                       se=chosen_c["se"].tolist(), tex=chosen_c["tex"], r2=chosen_c["r2"],
                       bic=chosen_c["bic"], k=chosen_c["k"], n=chosen_c["n"],
                       r2_growth=gc["r2"],
                       alternatives=[(r["name"], r["r2"], r["bic"]) for r in rows_c[:5]],
                       growth=dict(name=gc["name"], names=gc["names"], p=gc["p"].tolist(),
                                   se=gc["se"].tolist(), tex=gc["tex"], r2=gc["r2"],
                                   bic=gc["bic"], k=gc["k"], n=gc["n"], tcut=tcut)))
F[key] = rec
json.dump(F, open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json"), "w"), indent=1)
print("ratio", rec["ratio"]["name"], rec["ratio"]["r2"], rec["ratio"]["r2_growth"])
print("closed", rec["closed"]["name"], rec["closed"]["r2"], rec["closed"]["r2_growth"])
print("params", rec["ratio"]["p"])
