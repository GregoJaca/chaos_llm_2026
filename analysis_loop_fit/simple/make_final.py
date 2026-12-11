"""Final loop/replay figures: one exponential saturation law for every model.

Deliverables (PDF only, in analysis_loop_fit/out):
  pack_loop_ratio_universal_exp.pdf             raw median, exponential fit
  pack_loop_ratio_universal_exp_smooth3.pdf     3-point moving average, fit
  pack_loop_loglog_ds15_randqwen.pdf            long-horizon, raw
  pack_loop_loglog_ds15_randqwen_smooth3.pdf    long-horizon, 3-point MA

The fitted quantity is L(t)=ln[a_closed(t)/a_replay(t)]:

    L(t) = L_inf * (1 - exp(-t/tau)).

The raw variant fits and plots the measured median.  The _smooth3 variant
applies an endpoint-preserving centred 3-point moving average to the median
before fitting and plotting; the IQR band is always the measured one.  In the
long-horizon figure panel (a) is unchanged (measured response); only the fitted
ratio in panel (b) is smoothed in the _smooth3 version.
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
from summary import TAGS, CANONICAL_MODELS, resolve

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
PREVIEW = os.environ.get("FIT_PREVIEW")  # optional QA directory; never in out/

# One representative prompt per model.  The two long-horizon showcase models
# are pinned to prompt 1 so that the universal grid and the combined figure use
# the same reference orbit; for DeepSeek-1.5B prompt 1 is also the best prompt
# for the exponential law (R2_MA3 0.874 vs 0.823 for prompt 3).
PROMPTS = {
    "DeepSeek-1.5B": 1,
    "Qwen2.5-3B": 2,
    "Qwen3-4B": 1,
    "Qwen3.5-2B": 1,
    "Phi-4-mini": 1,
    "DeepSeek-14B": 1,
    "Qwen3-14B": 5,
    "Qwen3.5-9B": 5,
    "Phi-4": 1,
    "Mamba-130m": 3,
    "Pythia-410m": 3,
    "randQwen": 1,
}
CLEAN = ["DeepSeek-1.5B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Phi-4", "randQwen"]
FORM_LABEL = r"$L_\infty(1-e^{-t/\tau})$"
R2_FONTSIZE = 14.5
PANEL_LEGEND_FONTSIZE = 16.5


def save(fig, stem):
    fig.savefig(os.path.join(OUT, stem + ".pdf"), format="pdf",
                bbox_inches="tight", pad_inches=0.04)
    if PREVIEW:
        os.makedirs(PREVIEW, exist_ok=True)
        fig.savefig(os.path.join(PREVIEW, stem + ".png"), format="png",
                    dpi=170, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", stem)


def fit_exp(t, y):
    """Least-squares exponential saturation; returns params, errors, R2."""
    r = fit_form("exp0", t, y, nstarts=120)
    return dict(p=r["p"].tolist(), se=r["se"].tolist(), r2=float(r["r2"]),
                n=r["n"], tmax=float(np.max(t)))


# ---------------------------------------------------------------- load curves
D = B.load_filtered()
DATA = {}
for name in CANONICAL_MODELS:
    prompt = PROMPTS[name]
    rc = B.ratio_curves(D, TAGS[name], prompt=prompt)
    if rc is None:
        raise RuntimeError(f"no ratio data for {name} prompt {prompt}")
    t, med, lo, hi, n = rc
    DATA[name] = dict(prompt=prompt, t=np.asarray(t, float),
                      med=np.asarray(med, float),
                      lo=np.asarray(lo, float), hi=np.asarray(hi, float),
                      n=int(n), smooth=ma(med, 3))

FITS = {"universal": {}, "long": {}}


# ---------------------------------------------------------------- universal
def plot_universal(variant):
    B.apply_pub_style()
    B.apply_grid_style()
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4))
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        d = DATA[name]
        yfit = d["med"] if variant == "raw" else d["smooth"]
        r = fit_exp(d["t"], yfit)
        FITS["universal"].setdefault(name, {})[variant] = dict(
            prompt=d["prompt"], **r)
        c = B.MODEL_COL[name]
        ax.fill_between(d["t"], np.exp(np.maximum(d["lo"], -20)),
                        np.exp(d["hi"]), color=c, alpha=0.18, lw=0)
        ax.plot(d["t"], np.exp(yfit), color=c, lw=1.6)
        step = max(1, len(d["t"]) // 60)
        ax.plot(d["t"][::step], np.exp(yfit)[::step], "o", color=c, ms=3.0)
        tt = np.linspace(max(d["t"][0], 1), d["t"][-1], 400)
        ax.plot(tt, np.exp(pred("exp0", np.asarray(r["p"]), tt)),
                "k--", lw=1.3)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_yscale("log")
        B.plain_log_y(ax)
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.25)
        ax.text(0.96, 0.06, rf"$R^2={r['r2']:.2f}$",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=R2_FONTSIZE,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                          alpha=0.85))
    handles = [plt.Line2D([0], [0], color="#444444", lw=2.0),
               plt.Line2D([0], [0], color="k", ls="--", lw=1.6)]
    curve_label = ("median (IQR)" if variant == "raw"
                   else "median (IQR), MA3")
    B._shared_legend(fig, handles, [curve_label, "fit: " + FORM_LABEL],
                     ncol=2, y=1.01, fontsize=16.5)
    fig.supxlabel(r"$t$", y=0.01, fontsize=23)
    fig.supylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$",
                  x=0.01, fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    stem = "pack_loop_ratio_universal_exp"
    if variant != "raw":
        stem += "_smooth3"
    save(fig, stem)


# ---------------------------------------------------------------- long horizon
def matched_response(tag, prompt=1, long=3000):
    """Loop/replay medians over the same matched directions.

    ratio_curves() pools only the paired chunks (c1, c2), i.e. 32 directions.
    a_dir_norm()/pooled() would use all four loop chunks (64 directions) but
    only two replay chunks (32), so panel (a) must be restricted to the paired
    runs to keep the two medians on the same direction set.
    """
    ms = [m for m in D.pairs(label="loop_replay_loop", model=tag,
                             prompt=prompt, temp=1.0, mult=1, long=long,
                             paired=1)
          if D.arr(m, "lr_med") is not None]
    if not ms:
        return None, None
    out = {}
    for kind, field in (("loop", "run_a"), ("replay_loop", "run_b")):
        arrs = []
        for m in ms:
            rid = m.get(field)
            meta = resolve(D, m, rid) if rid else None
            if meta is None:
                continue
            a = D.arr(meta, "a_dir")
            if a is None:
                continue
            a = np.asarray(a, float)
            arrs.append(a / np.maximum(a[:, [0]], 1e-300))
        if not arrs:
            out[kind] = None
            continue
        an = np.concatenate(arrs, axis=0)
        out[kind] = dict(med=np.median(an, axis=0),
                         lo=np.percentile(an, 25, axis=0),
                         hi=np.percentile(an, 75, axis=0),
                         n=int(an.shape[0]))
    t0 = int(ms[0].get("t0", 1))
    stride = int(ms[0].get("stride", 8))
    n = len(out["loop"]["med"])
    t = t0 + stride * np.arange(n)
    return t, out


def plot_combined(variant):
    B.apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.9))
    for row, (tag, display) in enumerate((("ds15", "DeepSeek-1.5B"),
                                           ("randqwen", "randQwen"))):
        rc = B.ratio_curves(D, tag, prompt=1, long=3000)
        t, med, lo, hi, _ = rc
        t = np.asarray(t, float)
        yfit = med if variant == "raw" else ma(med, 3)
        r = fit_exp(t, yfit)
        FITS["long"].setdefault(display, {})[variant] = dict(
            prompt=1, **r)

        bottom = row == 1
        ax = axes[row, 0]
        tr, resp = matched_response(tag)
        for kind, key in (("loop", "loop"), ("replay_loop", "replay_loop")):
            if resp is None or resp.get(kind) is None:
                continue
            v = resp[kind]
            st = B.MODE_STYLE2[key]
            ax.fill_between(tr, np.maximum(v["lo"], 1e-8), v["hi"],
                            color=st["color"], alpha=0.14, lw=0)
            ax.plot(tr, v["med"], color=st["color"],
                    ls="-" if key == "loop" else "--", lw=1.7)
        ax.axhline(1.0, color="k", ls=":", lw=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        B.plain_log_y(ax)
        if bottom:
            ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$")
        ax.set_title(f"(a) {display}", loc="left")
        ax.grid(True, which="both", alpha=0.25)

        ax = axes[row, 1]
        ax.fill_between(t, np.exp(np.maximum(lo, -20)), np.exp(hi),
                        color="#2ca02c", alpha=0.15, lw=0)
        ax.plot(t, np.exp(yfit), color="#2ca02c", lw=1.5)
        tt = np.linspace(max(t[0], 1), t[-1], 400)
        ax.plot(tt, np.exp(pred("exp0", np.asarray(r["p"]), tt)),
                "k--", lw=1.5, label=rf"fit, $R^2={r['r2']:.2f}$")
        ax.axhline(1.0, color="k", ls=":", lw=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        B.plain_log_y(ax)
        if bottom:
            ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$")
        ax.set_title("(b)", loc="left")
        ax.legend(loc="lower right", fontsize=PANEL_LEGEND_FONTSIZE)
        ax.grid(True, which="both", alpha=0.25)

    loop_st = B.MODE_STYLE2["loop"]
    replay_st = B.MODE_STYLE2["replay_loop"]
    handles = [plt.Line2D([0], [0], color=loop_st["color"], lw=2.0),
               plt.Line2D([0], [0], color=replay_st["color"], ls="--", lw=2.0),
               plt.Line2D([0], [0], color="#2ca02c", lw=2.0)]
    B._shared_legend(fig, handles,
                     ["closed loop", "matched replay", "median ratio"],
                     ncol=3, y=1.005, fontsize=16.5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965), h_pad=1.8, w_pad=2.0)
    stem = "pack_loop_loglog_ds15_randqwen"
    if variant != "raw":
        stem += "_smooth3"
    save(fig, stem)


# ---------------------------------------------------------------- build
plot_universal("raw")
plot_universal("smooth3")
plot_combined("raw")
plot_combined("smooth3")
json.dump(FITS, open(os.path.join(HERE, "fits_final.json"), "w"), indent=1)

# ---------------------------------------------------------------- tables
ORDER = CANONICAL_MODELS
md = ["# Exponential saturation fits", "",
      r"$L(t)=L_\infty(1-e^{-t/\tau})$ fitted in log space to the median "
      r"$L(t)=\ln[a_{\rm closed}(t)/a_{\rm replay}(t)]$. The `MA3` columns "
      r"use an endpoint-preserving centred 3-point moving average; the `raw` "
      r"columns use the measured median. The universal grid uses one "
      r"representative prompt per model; the long-horizon rows use the "
      r"3000-token prompt-1 runs.", "",
      "## Universal grid (1600 tokens, one prompt per model)", "",
      "| model | prompt | dirs | L_inf raw | tau raw | R2 raw | "
      "L_inf MA3 | tau MA3 | R2 MA3 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for name in ORDER:
    a = FITS["universal"][name]["raw"]
    b = FITS["universal"][name]["smooth3"]
    md.append(f"| {name} | {DATA[name]['prompt']} | {DATA[name]['n']} | "
              f"{a['p'][0]:.4g} | {a['p'][1]:.4g} | {a['r2']:.3f} | "
              f"{b['p'][0]:.4g} | {b['p'][1]:.4g} | {b['r2']:.3f} |")
md += ["", "## Long-horizon runs (3000 tokens, prompt 1, 32 matched dirs)", "",
       "| model | L_inf raw | tau raw | R2 raw | L_inf MA3 | tau MA3 | R2 MA3 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for name in ("DeepSeek-1.5B", "randQwen"):
    a = FITS["long"][name]["raw"]
    b = FITS["long"][name]["smooth3"]
    md.append(f"| {name} | {a['p'][0]:.4g} | {a['p'][1]:.4g} | {a['r2']:.3f} | "
              f"{b['p'][0]:.4g} | {b['p'][1]:.4g} | {b['r2']:.3f} |")
open(os.path.join(OUT, "fit_table_exp.md"), "w",
     encoding="utf-8").write("\n".join(md) + "\n")

tex = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
       r"\caption{Exponential saturation law $L(t)=L_\infty(1-e^{-t/\tau})$ "
       r"fitted to every model in log space. One representative prompt per "
       r"model; parameters are from the endpoint-preserving 3-point moving "
       r"average of the median loop/replay ratio. The last column gives the "
       r"$R^2$ of the separate fit to the unsmoothed median.}",
       r"\label{tab:loop-exp}",
       r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
       r"model & prompt & $L_\infty$ & $\tau$ & $R^2_{\rm MA3}$ & "
       r"$R^2_{\rm raw}$ \\", r"\midrule"]
for name in ORDER:
    a = FITS["universal"][name]["raw"]
    b = FITS["universal"][name]["smooth3"]
    tex.append(f"{name} & {DATA[name]['prompt']} & {b['p'][0]:.3g} & "
               f"{b['p'][1]:.3g} & {b['r2']:.3f} & {a['r2']:.3f} " + r"\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
open(os.path.join(OUT, "fit_table_exp.tex"), "w",
     encoding="utf-8").write("\n".join(tex) + "\n")

with open(os.path.join(OUT, "fit_table_exp.csv"), "w", newline="",
          encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "model", "prompt", "variant", "n_dirs", "tmax",
                "L_inf", "L_inf_se", "tau", "tau_se", "r2"])
    for name in ORDER:
        for variant in ("raw", "smooth3"):
            v = FITS["universal"][name][variant]
            w.writerow(["universal", name, DATA[name]["prompt"], variant,
                        DATA[name]["n"], f"{v['tmax']:.0f}",
                        f"{v['p'][0]:.6g}", f"{v['se'][0]:.3g}",
                        f"{v['p'][1]:.6g}", f"{v['se'][1]:.3g}",
                        f"{v['r2']:.5f}"])
    for name in ("DeepSeek-1.5B", "randQwen"):
        for variant in ("raw", "smooth3"):
            v = FITS["long"][name][variant]
            w.writerow(["long3000", name, 1, variant, 32,
                        f"{v['tmax']:.0f}",
                        f"{v['p'][0]:.6g}", f"{v['se'][0]:.3g}",
                        f"{v['p'][1]:.6g}", f"{v['se'][1]:.3g}",
                        f"{v['r2']:.5f}"])
print("saved fits_final.json and fit_table_exp.{md,tex,csv}")
