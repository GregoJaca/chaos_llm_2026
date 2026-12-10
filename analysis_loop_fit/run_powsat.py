"""Compare the saturating power laws with Hill on ratio and closed-loop curves."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))
keys = [k for k, m in man.items() if m["campaign"] == "L1600"]
forms = ["powsat2", "powsat3", "powsat_off", "hill1", "hill_delay", "exp1"]

print("RATIO  L(t)=log(a_c/a_r)")
print(f"{'model':<16} " + " ".join(f"{f:>11}" for f in forms))
for key in keys:
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    vals = []
    for f in forms:
        r = fit_form(f, t, y, nstarts=60)
        vals.append(f"{r['r2']:.4f}" if r else "     -")
    print(f"{man[key]['model']:<16} " + " ".join(f"{v:>11}" for v in vals))

print("\nCLOSED LOOP  log a_c(t)")
print(f"{'model':<16} " + " ".join(f"{f:>11}" for f in forms))
for key in keys:
    t = z[key + "__t"].astype(float)
    y = np.log(np.maximum(z[key + "__medc"].astype(float), 1e-30))
    vals = []
    for f in forms:
        r = fit_form(f, t, y, nstarts=60)
        vals.append(f"{r['r2']:.4f}" if r else "     -")
    print(f"{man[key]['model']:<16} " + " ".join(f"{v:>11}" for v in vals))

print("\nparameters (ratio, powsat2 / powsat3):")
for key in keys:
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    r2 = fit_form("powsat2", t, y, nstarts=60)
    r3 = fit_form("powsat3", t, y, nstarts=60)
    print(f"{man[key]['model']:<16} A2={r2['p'][0]:7.3f} b2={r2['p'][1]:6.3f} R2={r2['r2']:.4f} | "
          f"A3={r3['p'][0]:7.3f} t0={r3['p'][1]:8.3g} b3={r3['p'][2]:6.3f} R2={r3['r2']:.4f} BIC={r3['bic']:.0f}")
