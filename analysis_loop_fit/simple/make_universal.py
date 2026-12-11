"""One 2-parameter formula for every model.

Each model uses one representative prompt (the same prompt for all candidate
laws, chosen to be clean for the two front-runners).  Fits are done on a
3-point moving average of the median log-ratio, with endpoints preserved.
"""
import os
import sys
import json
import csv
import numpy as np
import matplotlib.pyplot as plt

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

OUT = os.path.join(HERE, "out")
SCAN = json.load(open(os.path.join(HERE, "universal_scan_raw.json")))

FORMS = ["exp0", "powsat2", "hill_fix1", "log1", "power1"]
FIGS = [("exp0", "pack_loop_ratio_universal_exp"),
        ("hill_fix1", "pack_loop_ratio_universal_hyperbolic"),
        ("powsat2", "pack_loop_ratio_universal_powsat")]
FORM = {
    "exp0": (r"$A(1-e^{-t/\tau})$", ["A", "tau"]),
    "powsat2": (r"$A(1-t^{-\beta})$", ["A", "beta"]),
    "hill_fix1": (r"$A(t-1)/(\tau+t-1)$", ["A", "tau"]),
    "log1": (r"$A\ln(1+(t-1)/\tau)$", ["A", "tau"]),
    "power1": (r"$A(t-1)^{\beta}$", ["A", "beta"]),
}
SYM = {"A": "A", "tau": r"\tau", "beta": r"\beta"}
CLEAN = ["DeepSeek-1.5B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Phi-4", "randQwen"]


def save(fig, stem):
    fig.savefig(os.path.join(OUT, stem + ".pdf"), format="pdf",
                bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT, stem + ".png"), format="png", dpi=170,
                bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", stem)


def r2_of(y, yhat):
    y = np.asarray(y, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yhat) ** 2)) / ss if ss > 0 else np.nan


D = B.load_filtered()
data = {}
for name in CANONICAL_MODELS:
    prompt = int(SCAN[name]["_best"])
    rc = B.ratio_curves(D, TAGS[name], prompt=prompt)
    t, med, lo, hi, n = rc
    data[name] = dict(prompt=prompt, t=t, med=med, lo=lo, hi=hi, n=n,
                      smooth=ma(med, 3))

fits = {}
for name in CANONICAL_MODELS:
    d = data[name]
    fits[name] = {}
    for form in FORMS:
        r = fit_form(form, d["t"], d["smooth"], nstarts=120)
        yhat = pred(form, np.asarray(r["p"]), d["t"])
        yraw = pred(form, np.asarray(r["p"]), d["t"])
        fits[name][form] = dict(
            form=form, prompt=d["prompt"], n=d["n"], p=r["p"].tolist(),
            se=r["se"].tolist(), r2=float(r["r2"]),
            r2_smooth=r2_of(d["smooth"], yhat),
            r2_raw=r2_of(d["med"], yraw))

json.dump(fits, open(os.path.join(HERE, "fits_universal.json"), "w"), indent=1)

# ------------------------------------------------------------------ figures
B.apply_pub_style()
B.apply_grid_style()
for form, stem in FIGS:
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4))
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        d = data[name]
        v = fits[name][form]
        c = B.MODEL_COL[name]
        ax.fill_between(d["t"], np.exp(np.maximum(d["lo"], -20)),
                        np.exp(d["hi"]), color=c, alpha=0.18, lw=0)
        ax.plot(d["t"], np.exp(d["smooth"]), color=c, lw=1.6)
        step = max(1, len(d["t"]) // 60)
        ax.plot(d["t"][::step], np.exp(d["smooth"])[::step], "o", color=c,
                ms=3.0)
        tt = np.linspace(max(d["t"][0], 1), d["t"][-1], 400)
        ax.plot(tt, np.exp(pred(form, np.asarray(v["p"]), tt)), "k--", lw=1.3)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_yscale("log")
        B.plain_log_y(ax)
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.25)
        ax.text(0.96, 0.06, rf"$R^2={v['r2_smooth']:.2f}$",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=14.5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                          alpha=0.85))
    handles = [plt.Line2D([0], [0], color="#444444", lw=2.0),
               plt.Line2D([0], [0], color="k", ls="--", lw=1.6)]
    B._shared_legend(fig, handles,
                     ["median (IQR)", "fit: " + FORM[form][0]], ncol=2, y=1.01,
                     fontsize=16.5)
    fig.supxlabel(r"$t$", y=0.01, fontsize=23)
    fig.supylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$", x=0.01,
                  fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    save(fig, stem)

# ------------------------------------------------------------------ tables
ORDER = CANONICAL_MODELS
r2rows = []
for name in ORDER:
    v = fits[name]
    r2rows.append(dict(
        model=name, prompt=v["exp0"]["prompt"],
        **{f: v[f]["r2_smooth"] for f in FORMS}))

agg = {}
for label, names in (("all12", ORDER), ("clean8", CLEAN)):
    agg[label] = {}
    for f in FORMS:
        a = np.array([fits[n][f]["r2_smooth"] for n in names])
        agg[label][f] = dict(mean=float(a.mean()), median=float(np.median(a)),
                             min=float(a.min()))

lines = ["# One 2-parameter formula for every model", "",
         "One prompt per model (same prompt for every candidate law), 3-point "
         "moving average with endpoints preserved, least squares in log space. "
         "`R2` is on the smoothed median; the fit parameters are in the second "
         "table.", "",
         "## Candidate laws", "",
         "All have two parameters: exponential saturation $A(1-e^{-t/\\tau})$, "
         "saturating power law $A(1-t^{-\\beta})$, hyperbolic saturation "
         "$A(t-1)/(\\tau+t-1)$, logarithmic $A\\ln(1+(t-1)/\\tau)$, and pure "
         "power law $A(t-1)^\\beta$.", "",
         "## Fit quality ($R^2$ on the smoothed median)", "",
         "| model | prompt | exp | powsat | hyperbolic | log | power |",
         "|---|---:|---:|---:|---:|---:|---:|"]
for r in r2rows:
    lines.append(f"| {r['model']} | {r['prompt']} | " +
                 " | ".join(f"{r[f]:.3f}" for f in FORMS) + " |")
lines += ["", "| subset | statistic | exp | powsat | hyperbolic | log | power |",
          "|---|---|---:|---:|---:|---:|---:|"]
for label in ("all12", "clean8"):
    for stat in ("mean", "median", "min"):
        lines.append(f"| {label} | {stat} | " +
                     " | ".join(f"{agg[label][f][stat]:.3f}" for f in FORMS) +
                     " |")
lines += ["", "`clean8` excludes Qwen2.5-3B, Qwen3.5-9B, Mamba-130m and "
          "Pythia-410m (the noisy curves).", "",
          "## Recommended: exponential saturation", "",
          "| model | prompt | $A$ | $\\tau$ | $R^2$ smoothed | $R^2$ raw |",
          "|---|---:|---:|---:|---:|---:|"]
for name in ORDER:
    v = fits[name]["exp0"]
    lines.append(f"| {name} | {v['prompt']} | {v['p'][0]:.3g} | "
                 f"{v['p'][1]:.3g} | {v['r2_smooth']:.3f} | {v['r2_raw']:.3f} |")
open(os.path.join(OUT, "fit_table_universal.md"), "w",
     encoding="utf-8").write("\n".join(lines) + "\n")

tex = [r"\begin{table*}[t]", r"\centering", r"\small",
       r"\caption{Single two-parameter law fitted to every model. One representative prompt per model, 3-point moving average of the median loop/replay ratio, least squares in log space. Columns: exponential $A(1-e^{-t/\tau})$, saturating power $A(1-t^{-\beta})$, hyperbolic $A(t-1)/(\tau+t-1)$, logarithmic $A\ln(1+(t-1)/\tau)$, pure power $A(t-1)^\beta$. The last three rows aggregate all twelve models and the eight non-noisy models (excluding Qwen2.5-3B, Qwen3.5-9B, Mamba-130m and Pythia-410m).}",
       r"\label{tab:universal-r2}",
       r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
       r"model & prompt & exp & powsat & hyperbolic & log & power \\",
       r"\midrule"]
for r in r2rows:
    tex.append(f"{r['model']} & {r['prompt']} & " +
               " & ".join(f"{r[f]:.3f}" for f in FORMS) + r" \\")
tex += [r"\midrule"]
for label, disp in (("all12", "all 12"), ("clean8", "clean 8")):
    for stat in ("mean", "median", "min"):
        tex.append(f"{disp} ({stat}) & & " +
                   " & ".join(f"{agg[label][f][stat]:.3f}" for f in FORMS) +
                   r" \\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", "",
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Recommended single law, $L(t)=A(1-e^{-t/\tau})$, fitted to each model. $R^2_{\rm sm}$ is on the 3-point smoothed median used for the fit; $R^2_{\rm raw}$ evaluates the same fit on the unsmoothed median.}",
        r"\label{tab:universal-exp}",
        r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
        r"model & prompt & $A$ & $\tau$ & $R^2_{\rm sm}$ & $R^2_{\rm raw}$ \\",
        r"\midrule"]
for name in ORDER:
    v = fits[name]["exp0"]
    tex.append(f"{name} & {v['prompt']} & {v['p'][0]:.3g} & {v['p'][1]:.3g} & "
               f"{v['r2_smooth']:.3f} & {v['r2_raw']:.3f} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
open(os.path.join(OUT, "fit_table_universal.tex"), "w",
     encoding="utf-8").write("\n".join(tex) + "\n")

with open(os.path.join(OUT, "fit_table_universal.csv"), "w", newline="",
          encoding="utf-8") as f:
    cols = ["model", "prompt"] + FORMS + ["exp_A", "exp_tau",
                                          "exp_r2_smooth", "exp_r2_raw"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for name in ORDER:
        v = fits[name]
        w.writerow(dict(model=name, prompt=v["exp0"]["prompt"],
                        **{f: f"{v[f]['r2_smooth']:.4f}" for f in FORMS},
                        exp_A=f"{v['exp0']['p'][0]:.5g}",
                        exp_tau=f"{v['exp0']['p'][1]:.5g}",
                        exp_r2_smooth=f"{v['exp0']['r2_smooth']:.4f}",
                        exp_r2_raw=f"{v['exp0']['r2_raw']:.4f}"))

print("\n".join(lines))
