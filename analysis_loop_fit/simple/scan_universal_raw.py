"""Choose one prompt per model that is clean both before and after smoothing."""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis_phase2"))
sys.path.insert(0, os.path.join(ROOT, "analysis_update"))
sys.path.insert(0, os.path.join(ROOT, "analysis_loop_fit"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_paper_pdfs as B
from fitforms import fit_form
from predict import pred
from smoothing import ma
from summary import TAGS, CANONICAL_MODELS

FORMS = ["exp0", "hill_fix1"]
CLEAN = ["DeepSeek-1.5B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Phi-4", "randQwen"]


def r2_of(y, yhat):
    y = np.asarray(y, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / ss if ss > 0 else np.nan


D = B.load_filtered()
out = {}
for name in CANONICAL_MODELS:
    tag = TAGS[name]
    out[name] = {}
    print(f"\n=== {name}")
    for p in range(1, 9):
        rc = B.ratio_curves(D, tag, prompt=p)
        if rc is None:
            continue
        t, med, lo, hi, n = rc
        sm = ma(med, 3)
        vals = {}
        for f in FORMS:
            r = fit_form(f, t, sm, nstarts=60)
            if r is None:
                continue
            yhat = pred(f, np.asarray(r["p"]), t)
            vals[f] = dict(r2_smooth=r2_of(sm, yhat),
                           r2_raw=r2_of(med, yhat),
                           p=r["p"].tolist())
        if len(vals) != len(FORMS):
            continue
        score = float(np.mean([min(vals[f]["r2_smooth"], vals[f]["r2_raw"])
                               for f in FORMS]))
        out[name][str(p)] = dict(n=int(n), tmax=float(t[-1]), score=score,
                                 vals=vals)
        print(f"  p{p}: score={score:.3f}  " + "  ".join(
            f"{f}: sm={vals[f]['r2_smooth']:.3f} raw={vals[f]['r2_raw']:.3f}"
            for f in FORMS))
    if out[name]:
        best = max(out[name], key=lambda k: out[name][k]["score"])
        out[name]["_best"] = best
        print(f"  -> best prompt {best} (score={out[name][best]['score']:.3f})")

json.dump(out, open(os.path.join(HERE, "universal_scan_raw.json"), "w"),
          indent=1)
print("\nsaved universal_scan_raw.json")
