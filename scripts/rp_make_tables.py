"""Emit the revised paper tables from the RR=0.03 RQA table.

AR includes ar_greedy, free_run_ar, ar_pecs and ind. CRN is a sampling
control and is not used in these tables.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "writing" / "Chaos_in_LLM" / "figures_pdf" / "RP" / "paper_selected"
TR = ("ds15", "qwen25", "qwen34", "qwen35", "phi", "pythia410")
AR = {"ar_greedy", "free_run_ar", "ar_pecs", "ind"}
MODES = [
    (AR, "AR"),
    ({"teacher_forced"}, "Teacher-forced"),
    ({"loop", "soft_loop"}, "Closed loop"),
    ({"replay"}, "Replay"),
]
NAME = {
    "ds15": "DeepSeek-1.5B", "qwen25": "Qwen2.5-3B", "qwen34": "Qwen3-4B",
    "qwen35": "Qwen3.5-2B", "phi": "Phi-4-mini", "pythia410": "Pythia-410M",
    "mamba130": "Mamba-130M", "mamba370": "Mamba-370M", "mamba790": "Mamba-790M",
    "randqwen_g0.35": "randQwen (g=0.35)", "randqwen_g1.0": "randQwen (g=1.0)",
    "randqwen_g4.0": "randQwen (g=4.0)",
}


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
    out = {"label": label, "n": len(ps)}
    for k in ("det", "lam", "tt"):
        a = np.array([p[0][k] for p in ps])
        b = np.array([p[1][k] for p in ps])
        out[k + "1"] = a.mean()
        out[k + "L"] = b.mean()
        out[k + "pct"] = 100 * (b.mean() / a.mean() - 1) if a.mean() != 0 else np.nan
        out[k + "up"] = 100 * np.mean(b > a)
    out["p_det"] = wilcoxon([p[1]["det"] - p[0]["det"] for p in ps]).pvalue if len(ps) >= 6 else np.nan
    return out


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", name)


pairs = load()
ar = [p for p in pairs if p[0]["mode"] in AR]
groups = [
    ("Trained Transformer", [p for p in ar if p[0]["model"] in TR]),
    ("Mamba (130/370/790M)", [p for p in ar if p[0]["model"].startswith("mamba")]),
    ("randQwen (g=0.35/1/4)", [p for p in ar if p[0]["model"].startswith("randqwen")]),
]
g = [summary(ps, lab) for lab, ps in groups]


def group_table(name, metric, title, caption):
    lines = [
        r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{{title}}}",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        rf"Group & $n$ & {metric}$_1$ & {metric}$_L$ & $\Delta${metric} & up \\", r"\midrule",
    ]
    for r in g:
        lines.append(
            f"{r['label']} & {r['n']} & {r[metric.lower()+'1']:.3f} & {r[metric.lower()+'L']:.3f} & "
            f"{r[metric.lower()+'pct']:+.1f}\\% & {r[metric.lower()+'up']:.0f}\\% \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write(name, lines)


group_table(
    "tab_rp_groups.tex", "DET",
    "tab:rp_groups",
    r"First-to-last-layer change of DET for autoregressive trajectories at RR $=0.03$, "
    r"grouped by network type. $\Delta$DET is the relative change of the mean; ``up'' is the "
    r"fraction of trajectories with a positive change. AR includes all autoregressive trajectories used in the main analysis.",
)
group_table(
    "tab_rp_groups_lam.tex", "LAM",
    "tab:rp_groups_lam",
    r"First-to-last-layer change of LAM for the same groups and trajectories as "
    r"Table~\ref{tab:rp_groups}.",
)
group_table(
    "tab_rp_groups_tt.tex", "TT",
    "tab:rp_groups_tt",
    r"First-to-last-layer change of TT for the same groups and trajectories as "
    r"Table~\ref{tab:rp_groups}.",
)

lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{Relative first-to-last-layer changes of DET, LAM and TT for the groups of "
    r"Table~\ref{tab:rp_groups}.}",
    r"\label{tab:rp_groups_delta}",
    r"\begin{tabular}{lrrr}", r"\toprule",
    r"Group & $\Delta$DET & $\Delta$LAM & $\Delta$TT \\", r"\midrule",
]
for r in g:
    lines.append(f"{r['label']} & {r['detpct']:+.1f}\\% & {r['lampct']:+.1f}\\% & {r['ttpct']:+.1f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_rp_groups_delta.tex", lines)

# mode tables (trained Transformers only)
tr = [p for p in pairs if p[0]["model"] in TR]
m = [summary([p for p in tr if p[0]["mode"] in ms], lab) for ms, lab in MODES]
lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{First-to-last-layer change of DET at RR $=0.03$ for trained Transformer models, "
    r"split by generation mode. $\Delta$DET is the relative change of the mean; ``up'' is the "
    r"fraction of trajectories with a positive change.}",
    r"\label{tab:rp_modes}",
    r"\begin{tabular}{lrrrr}", r"\toprule",
    r"Mode & DET$_1$ & DET$_L$ & $\Delta$DET & up \\", r"\midrule",
]
for r in m:
    lines.append(f"{r['label']} & {r['det1']:.3f} & {r['detL']:.3f} & {r['detpct']:+.1f}\\% & {r['detup']:.0f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_rp_modes.tex", lines)

lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{Relative first-to-last-layer changes of DET, LAM and TT by generation mode for "
    r"trained Transformer models.}",
    r"\label{tab:rp_modes_delta}",
    r"\begin{tabular}{lrrr}", r"\toprule",
    r"Mode & $\Delta$DET & $\Delta$LAM & $\Delta$TT \\", r"\midrule",
]
for r in m:
    lines.append(f"{r['label']} & {r['detpct']:+.1f}\\% & {r['lampct']:+.1f}\\% & {r['ttpct']:+.1f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_rp_modes_delta.tex", lines)

# optional per-model table, merged AR
lines = [
    r"\begin{table}[H]", r"\centering",
    r"\caption{Autoregressive trajectories only: first-to-last-layer change of DET at "
    r"RR $=0.03$ for each model. $\Delta$DET is the relative change of the mean. Models with "
    r"$n<3$ are omitted.}",
    r"\label{tab:rp_models_all}",
    r"\begin{tabular}{lrrrr}", r"\toprule",
    r"Model & $n$ & DET$_1$ & DET$_L$ & $\Delta$DET \\", r"\midrule",
]
order = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "pythia410",
         "mamba130", "mamba370", "mamba790",
         "randqwen_g0.35", "randqwen_g1.0", "randqwen_g4.0"]
for key in order:
    ps = [p for p in ar if p[0]["model"] == key]
    if len(ps) < 3:
        continue
    r = summary(ps, NAME.get(key, key))
    lines.append(f"{r['label']} & {r['n']} & {r['det1']:.3f} & {r['detL']:.3f} & {r['detpct']:+.1f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_rp_models_all.tex", lines)
