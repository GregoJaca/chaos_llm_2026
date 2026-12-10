"""Old exponential vs selected fit: comparison table (full and growth-window R2)."""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
from fitforms import fit_form
from growthwin import growth_window

D = os.path.join(HERE, "analysis_loop_fit", "data")
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
H1 = json.load(open(os.path.join(HERE, "analysis_loop_fit", "fits_l1600.json")))
ORDER = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B", "Phi-4", "Mamba-130m",
         "Pythia-410m", "randQwen"]

rows = []
for m in ORDER:
    key = m + "__L1600"
    t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
    tcut = F[key]["ratio"]["tcut"]; mask = t <= tcut
    old_full = {f["name"]: f for f in H1[key]["fits"]}["exp0"]["r2"]
    old_g = fit_form("exp0", t[mask], y[mask], nstarts=40)["r2"]
    new = F[key]["ratio"]
    rows.append(dict(model=m, old_full=old_full, old_g=old_g,
                     new_full=new["r2"], new_g=new["r2_growth"], form=new["name"],
                     k=new["k"], tcut=tcut, gain_full=new["r2"] - old_full,
                     gain_g=new["r2_growth"] - old_g))

# long-horizon ds15 row
key = "DeepSeek-1.5B__L3000"
t = z[key + "__t"].astype(float); y = z[key + "__med"].astype(float)
tcut = F[key]["ratio"]["tcut"]; mask = t <= tcut
rows.append(dict(model="DeepSeek-1.5B (L3000)", old_full=0.6131,
                 old_g=fit_form("exp0", t[mask], y[mask], nstarts=40)["r2"],
                 new_full=F[key]["ratio"]["r2"], new_g=F[key]["ratio"]["r2_growth"],
                 form=F[key]["ratio"]["name"], k=F[key]["ratio"]["k"], tcut=tcut,
                 gain_full=F[key]["ratio"]["r2"] - 0.6131,
                 gain_g=F[key]["ratio"]["r2_growth"] - fit_form("exp0", t[mask], y[mask], nstarts=40)["r2"]))

lines = ["# Fit-quality comparison", "",
         "Current paper form: $A(1-e^{-t/\\tau})$ (zero at $t=0$). New: per-model selection from Table 1.",
         "`R2g` is evaluated on the same growth window (post-saturation tail removed) for both forms.", "",
         "| model | old R2 (full) | new R2 (full) | gain | old R2g | new R2g | gain | selected form | k |",
         "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
for r in rows:
    lines.append(f"| {r['model']} | {r['old_full']:.4f} | {r['new_full']:.4f} | {r['gain_full']:+.3f} | "
                 f"{r['old_g']:.4f} | {r['new_g']:.4f} | {r['gain_g']:+.3f} | {r['form']} | {r['k']} |")
open(os.path.join(OUT, "fit_quality_comparison.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

with open(os.path.join(OUT, "fit_quality_comparison.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

print("\n".join(lines))
