"""Emit paper-ready LaTeX tables directly from the RQA CSVs."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "writing" / "Chaos_in_LLM" / "figures_pdf" / "RP" / "paper_selected"

ITEM = {
    "A_linguistics": r"AR greedy, linguistics/syntax",
    "B_long4k_p5": r"AR greedy, 4k prompt p5",
    "C_replay_T01": r"Replay, $T=0.1$",
    "D_pecs": r"AR PECs, interstellar propulsion",
}
TRAINED = ("ds15", "qwen25", "qwen34", "qwen35", "phi", "pythia410")


def fmt(x, nd=3):
    return f"{float(x):.{nd}f}"


def load():
    rows = list(csv.DictReader(open(ROOT / "results/rp_paper/rqa_all_rr003.csv", encoding="utf-8")))
    for r in rows:
        for k in ("det", "lam", "tt"):
            r[k] = float(r[k])
    by = {}
    for r in rows:
        by.setdefault(r["relpath"], {})[r["layer"]] = r
    return [(v["first"], v["last"]) for v in by.values() if "first" in v and "last" in v]


def summary(ps, label):
    a = np.array([p[0]["det"] for p in ps])
    b = np.array([p[1]["det"] for p in ps])
    la = np.array([p[0]["lam"] for p in ps])
    lb = np.array([p[1]["lam"] for p in ps])
    p = wilcoxon(b - a).pvalue if len(ps) >= 6 else float("nan")
    return dict(label=label, n=len(ps), det1=a.mean(), detL=b.mean(),
                pct=100 * (b.mean() / a.mean() - 1), up=100 * np.mean(b > a),
                p=p, lam1=la.mean(), lamL=lb.mean())


def write(path, lines):
    (OUT / path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", path)


# ---------- Table 1: selected examples ----------
sel = list(csv.DictReader(open(ROOT / "results/rp_paper/selected_rqa.csv", encoding="utf-8")))
lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{Recurrence quantification for the candidate first/last-layer pairs at RR $=0.03$. "
    r"$N$ is the number of generated tokens.}",
    r"\label{tab:rp_selected}",
    r"\begin{tabular}{llrrrr}", r"\toprule",
    r"Trajectory & Layer & $N$ & DET & LAM & TT \\", r"\midrule",
]
for pid in ["A_linguistics", "B_long4k_p5", "C_replay_T01", "D_pecs"]:
    sub = [r for r in sel if r["item"] == pid and abs(float(r["rr"]) - 0.03) < 1e-9]
    for i, r in enumerate(sub):
        name = ITEM[pid] if i == 0 else ""
        lines.append(f"{name} & {r['layer']} & {r['N']} & {fmt(r['det'])} & "
                     f"{fmt(r['lam'])} & {fmt(r['tt'],2)} \\\\")
    lines.append(r"\midrule" if pid != "D_pecs" else r"\bottomrule")
lines += [r"\end{tabular}", r"\end{table}"]
write("tab_rp_selected.tex", lines)

# ---------- Table 2: trained vs controls (AR only) ----------
pairs = load()
ar = [p for p in pairs if p[0]["mode"] in ("ar_greedy", "free_run_ar")]
groups = [
    ("Trained Transformer", lambda m: m in TRAINED),
    ("Mamba (130/370/790M)", lambda m: m.startswith("mamba")),
    ("randQwen (g=0.35/1/4)", lambda m: m.startswith("randqwen")),
    ("Pythia-410M step 0", lambda m: m == "pythia410_step0"),
]
rows = [summary([p for p in ar if f(p[0]["model"])], lab) for lab, f in groups]
lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{First-to-last-layer change for autoregressive trajectories at RR $=0.03$, "
    r"grouped by network type. $\Delta$DET is the relative change of the mean; ``up'' is the "
    r"fraction of trajectories with a positive change; $p$ is a two-sided Wilcoxon signed-rank test.}",
    r"\label{tab:rp_groups}",
    r"\begin{tabular}{lrrrrrr}", r"\toprule",
    r"Group & $n$ & DET$_1$ & DET$_L$ & $\Delta$DET & up & $p$ \\", r"\midrule",
]
for r in rows:
    pstr = "--" if not np.isfinite(r["p"]) else f"{r['p']:.0e}".replace("e-0", r"\times10^{-")
    if np.isfinite(r["p"]):
        mant, exp = f"{r['p']:.1e}".split("e")
        pstr = f"${mant}\\times10^{{{int(exp)}}}$"
    lines.append(f"{r['label']} & {r['n']} & {fmt(r['det1'])} & {fmt(r['detL'])} & "
                 f"{r['pct']:+.1f}\\% & {r['up']:.0f}\\% & {pstr} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_rp_groups.tex", lines)

# ---------- Table 3: generation modes, trained Transformers ----------
tr = [p for p in pairs if p[0]["model"] in TRAINED]
modes = [
    (("ar_greedy", "free_run_ar"), "AR"),
    (("teacher_forced",), "Teacher-forced"),
    (("loop", "soft_loop"), "Closed loop"),
    (("replay",), "Replay"),
    (("ar_pecs",), "PECs"),
    (("crn", "ind"), "CRN+IND"),
]
rows = [summary([p for p in tr if p[0]["mode"] in ms], lab) for ms, lab in modes]
rows = [r for r in rows if r["n"] >= 3]
lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{First-to-last-layer change at RR $=0.03$ for trained Transformer models, "
    r"split by generation mode. The layer effect persists across all modes.}",
    r"\label{tab:rp_modes}",
    r"\begin{tabular}{lrrrrrr}", r"\toprule",
    r"Mode & $n$ & DET$_1$ & DET$_L$ & $\Delta$DET & up & $p$ \\", r"\midrule",
]
for r in rows:
    mant, exp = f"{r['p']:.1e}".split("e")
    pstr = f"${mant}\\times10^{{{int(exp)}}}$" if np.isfinite(r["p"]) else "--"
    lines.append(f"{r['label']} & {r['n']} & {fmt(r['det1'])} & {fmt(r['detL'])} & "
                 f"{r['pct']:+.1f}\\% & {r['up']:.0f}\\% & {pstr} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_rp_modes.tex", lines)
