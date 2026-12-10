"""Run the repo's universal curvefit library on the pooled median log-ratio curves."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
from chaos_llm.curvefit import fit_curve  # noqa

D = os.path.join(HERE, "analysis_loop_fit", "data")
z = np.load(os.path.join(D, "phase2_both.npz"))
man = json.load(open(os.path.join(D, "phase2_both_manifest.json")))

for key, meta in man.items():
    if meta["campaign"] != "L1600":
        continue
    t = z[key + "__t"].astype(float)
    y = z[key + "__med"].astype(float)
    r = fit_curve(t, y, log_mode="native")
    print(f"=== {meta['model']}  best={r.best.name} R2={r.best.r2:.4f} BIC={r.best.bic:.1f}")
    for f in r.fits[:5]:
        print(f"   {f.name:<18} R2={f.r2:.4f} R2fit={f.r2_fit:.4f} dBIC={r.delta_bic(f):7.1f}  {f.line()}")
    print()
