"""Fit every per-pair trajectory separately with each candidate form; summarize parameters."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import FORMS, fit_form  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "pairs.npz"))
man = json.load(open(os.path.join(D, "pairs_manifest.json")))
models = list(dict.fromkeys(m["model"] for m in man.values()))

names = ["hill1", "hill_delay", "weib1", "weib_delay", "exp1"]
summary = {}
print(f"{'model':<15} {'form':<11} {'n':>3} {'medR2':>6} {'minR2':>6}  median params")
for model in models:
    keys = [k for k, m in man.items() if m["model"] == model]
    for nm in names:
        rows = []
        for k in keys:
            t = z[k + "__t"].astype(float)
            y = z[k + "__med"].astype(float)
            # skip degenerate flat trajectories (no measurable amplification)
            if not np.isfinite(y).all() or (y[-1] - y.min()) < 0.3:
                continue
            r = fit_form(nm, t, y, nstarts=40)
            if r is not None:
                rows.append((k, r))
        if not rows:
            continue
        r2 = np.array([r["r2"] for _, r in rows])
        P = np.array([r["p"] for _, r in rows])
        pnames = rows[0][1]["names"]
        medp = np.median(P, 0)
        q1, q3 = np.percentile(P, [25, 75], 0)
        ps = ", ".join(f"{n}={v:.3g}[{a:.2g},{b:.2g}]" for n, v, a, b in zip(pnames, medp, q1, q3))
        summary.setdefault(model, {})[nm] = dict(
            n=len(rows), r2=r2.tolist(), params=P.tolist(), pnames=pnames,
            med=medp.tolist(), q1=q1.tolist(), q3=q3.tolist())
        print(f"{model:<15} {nm:<11} {len(rows):>3} {np.median(r2):6.3f} {r2.min():6.3f}  {ps}")
    print()
json.dump(summary, open(os.path.join(HERE, "analysis_loop_fit", "fits_pairs.json"), "w"), indent=1)
print("saved fits_pairs.json")
