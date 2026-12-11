"""Concise table for the simple fits (raw, 3-point MA, Savitzky-Golay)."""
import os
import json
import csv

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "out")
F = json.load(open(os.path.join(HERE, "fits_simple.json")))

ORDER = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B", "Phi-4", "Mamba-130m",
         "Pythia-410m", "randQwen"]

FORM = {
    "exp0": (r"$A(1-e^{-t/\tau})$", ["A", "tau"]),
    "powsat2": (r"$A(1-t^{-\beta})$", ["A", "beta"]),
    "hill_fix1": (r"$A(t-1)/(\tau+t-1)$", ["A", "tau"]),
    "power1": (r"$A(t-1)^{\beta}$", ["A", "beta"]),
    "hill1": (r"$A(t-1)^{\beta}/[\tau^{\beta}+(t-1)^{\beta}]$", ["A", "tau", "beta"]),
}
SYM = {"A": "A", "tau": r"\tau", "beta": r"\beta"}


def params(v, tex=False):
    names = FORM[v["form"]][1]
    out = []
    for n, x, e in zip(names, v["p"], v["se"]):
        if tex:
            out.append(rf"${SYM[n]}={x:.3g}\pm{e:.2g}$")
        else:
            out.append(f"{n}={x:.3g}±{e:.2g}")
    return ", ".join(out)


rows = []
for m in ORDER:
    v = F[m + " (raw)"]
    vm = F[m + " (ma3)"]
    vs = F[m + " (savgol)"]
    rows.append(dict(model=m, prompt=v["prompt"], n=v["n"], tmax=v["tmax"],
                     form=v["form"], formula=FORM[v["form"]][0],
                     params=params(v), params_tex=params(v, True),
                     r2=v["r2"], r2_ma3=vm["r2"], r2_savgol=vs["r2"]))

lines = ["# Simple loop-ratio fits", "",
         "One prompt per model (a clean representative orbit), one 2- or 3-parameter fit. "
         "The plotted quantity is $L(t)=\\log(a_{\\rm closed}/a_{\\rm replay})$; $R^2$ is in log space. "
         "`R2 MA3` and `R2 SG` refit the same form to a 3-point moving average and a 5-point "
         "quadratic Savitzky-Golay smoothing of the median curve.", "",
         "| model | prompt | dirs | formula | parameters | R2 raw | R2 MA3 | R2 SG |",
         "|---|---:|---:|---|---|---:|---:|---:|"]
for r in rows:
    lines.append(f"| {r['model']} | {r['prompt']} | {r['n']} | {r['formula']} | "
                 f"{r['params']} | {r['r2']:.3f} | {r['r2_ma3']:.3f} | "
                 f"{r['r2_savgol']:.3f} |")
open(os.path.join(OUT, "fit_table_simple.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

tex = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
       r"\caption{Simple fits to the loop/replay ratio $L(t)=\log(a_{\rm closed}/a_{\rm replay})$ at $T=1$ (last saved layer). Each model uses one representative prompt and 64 directions. The last two columns refit the same form after a 3-point moving average (MA3) or a 5-point quadratic Savitzky-Golay (SG) smoothing of the median curve.}",
       r"\label{tab:loop-ratio-simple}",
       r"\begin{tabular}{@{}l r l l r r r@{}}", r"\toprule",
       r"model & prompt & form & parameters & $R^2$ raw & $R^2$ MA3 & $R^2$ SG \\",
       r"\midrule"]
for r in rows:
    tex.append(f"{r['model']} & {r['prompt']} & {r['formula']} & {r['params_tex']} & "
               f"{r['r2']:.3f} & {r['r2_ma3']:.3f} & {r['r2_savgol']:.3f} \\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
open(os.path.join(OUT, "fit_table_simple.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")

with open(os.path.join(OUT, "fit_table_simple.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("\n".join(lines))
