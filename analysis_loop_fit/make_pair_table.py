"""Per-trajectory (per prompt/chunk) Hill-fit summary."""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(os.path.join(HERE, "analysis_loop_fit", "fits_pairs.json")))
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
ORDER = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B", "Phi-4", "Mamba-130m",
         "Pythia-410m", "randQwen"]

lines = ["# Per-trajectory fits (single Hill, 3 parameters)", "",
         "Each row fits every matched prompt/chunk trajectory separately with "
         "$L(t)=A\\,(t-1)^\\beta/[\\tau^\\beta+(t-1)^\\beta]$ and summarises the parameter distribution. "
         "`frac R2>0.8` is the fraction of trajectories described by the single-channel law.", "",
         "| model | trajectories | median R2 | min R2 | frac R2>0.8 | median A | median tau | median beta |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
rows = []
for m in ORDER:
    h = P.get(m, {}).get("hill1")
    if not h:
        continue
    r2 = np.array(h["r2"]); p = np.array(h["params"])
    rec = dict(model=m, n=len(r2), med_r2=float(np.median(r2)), min_r2=float(r2.min()),
               frac=float(np.mean(r2 > 0.8)), A=float(np.median(p[:, 0])),
               tau=float(np.median(p[:, 1])), beta=float(np.median(p[:, 2])))
    rows.append(rec)
    lines.append(f"| {m} | {rec['n']} | {rec['med_r2']:.3f} | {rec['min_r2']:.3f} | {rec['frac']:.2f} | "
                 f"{rec['A']:.3g} | {rec['tau']:.3g} | {rec['beta']:.3g} |")
open(os.path.join(OUT, "fit_table_per_trajectory.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "fit_table_per_trajectory.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("\n".join(lines))
