"""Optional appendix table: AR-only layer effect per model."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "writing" / "Chaos_in_LLM" / "figures_pdf" / "RP" / "paper_selected"
NAME = {
    "ds15": "DeepSeek-1.5B", "qwen25": "Qwen2.5-3B", "qwen34": "Qwen3-4B",
    "qwen35": "Qwen3.5-2B", "phi": "Phi-4-mini", "pythia410": "Pythia-410M",
    "pythia410_step0": "Pythia-410M (step 0)", "mamba130": "Mamba-130M",
    "mamba370": "Mamba-370M", "mamba790": "Mamba-790M",
    "randqwen_g0.35": "randQwen (g=0.35)", "randqwen_g1.0": "randQwen (g=1.0)",
    "randqwen_g4.0": "randQwen (g=4.0)",
}
ORDER = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "pythia410",
         "mamba130", "mamba370", "mamba790",
         "randqwen_g0.35", "randqwen_g1.0", "randqwen_g4.0", "pythia410_step0"]

rows = list(csv.DictReader(open(ROOT / "results/rp_paper/rqa_all_rr003.csv", encoding="utf-8")))
for r in rows:
    r["det"] = float(r["det"])
by = {}
for r in rows:
    by.setdefault(r["relpath"], {})[r["layer"]] = r
pairs = [(v["first"], v["last"]) for v in by.values() if "first" in v and "last" in v]
ar = [p for p in pairs if p[0]["mode"] in ("ar_greedy", "free_run_ar")]

lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{Autoregressive trajectories only: first-to-last-layer change at RR $=0.03$ for each model. "
    r"$\Delta$DET is relative to the first-layer mean; ``up'' is the fraction of trajectories with a positive change.}",
    r"\label{tab:rp_models_all}",
    r"\begin{tabular}{lrrrrrr}", r"\toprule",
    r"Model & $n$ & DET$_1$ & DET$_L$ & $\Delta$DET & up & $p$ \\", r"\midrule",
]
for m in ORDER:
    ps = [p for p in ar if p[0]["model"] == m]
    if len(ps) < 3:
        continue
    a = np.array([p[0]["det"] for p in ps])
    b = np.array([p[1]["det"] for p in ps])
    p = wilcoxon(b - a).pvalue if len(ps) >= 6 else float("nan")
    pstr = "--"
    if np.isfinite(p):
        mant, exp = f"{p:.1e}".split("e")
        pstr = f"${mant}\\times10^{{{int(exp)}}}$"
    lines.append(f"{NAME.get(m,m)} & {len(ps)} & {a.mean():.3f} & {b.mean():.3f} & "
                 f"{100*(b.mean()/a.mean()-1):+.1f}\\% & {100*np.mean(b>a):.0f}\\% & {pstr} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_rp_models_all.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote tab_rp_models_all.tex")
