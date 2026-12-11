"""Simple, publication-style fits for the loop/replay ratio.

One prompt per model (a clean representative orbit), one 2- or 3-parameter law
per panel.  Figures use the exact plotting code/style of the paper's existing
pack_loop_ratio_per_model_linlog.pdf and pack_loop_loglog_*.pdf.

Three versions of the per-model grid are produced: raw medians, a 3-point
centred moving average, and a 5-point quadratic Savitzky-Golay filter.  The
latter two fit the smoothed median (the IQR band is left as measured).
"""
import os
import sys
import json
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
from smoothing import ma, sg
from summary import TAGS, CANONICAL_MODELS

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

# model -> (form, prompt).  Prompts are independent reference orbits; these are
# the clean, representative ones (see README for the per-prompt scan).
CONFIG = {
    "DeepSeek-1.5B": ("powsat2", 3),
    "Qwen2.5-3B":    ("hill_fix1", 2),
    "Qwen3-4B":      ("exp0", 1),
    "Qwen3.5-2B":    ("hill_fix1", 1),
    "Phi-4-mini":    ("exp0", 1),
    "DeepSeek-14B":  ("hill1", 4),
    "Qwen3-14B":     ("hill1", 5),
    "Qwen3.5-9B":    ("exp0", 5),
    "Phi-4":         ("hill1", 1),
    "Mamba-130m":    ("powsat2", 2),
    "Pythia-410m":   ("power1", 1),
    "randQwen":      ("exp0", 1),
}

LABEL = {
    "exp0": r"$A(1-e^{-t/\tau})$",
    "powsat2": r"$A(1-t^{-\beta})$",
    "hill_fix1": r"$A\,(t-1)/(\tau+t-1)$",
    "power1": r"$A\,(t-1)^{\beta}$",
    "hill1": r"$A\,(t-1)^{\beta}/[\tau^{\beta}+(t-1)^{\beta}]$",
}

SHORT = {
    "exp0": "exponential saturation",
    "powsat2": "saturating power law",
    "hill_fix1": "hyperbolic",
    "power1": "power law",
    "hill1": "sigmoid (Hill)",
}

R2_FONTSIZE = 14.5
B_LEGEND_FONTSIZE = 16.5


def save(fig, stem):
    fig.savefig(os.path.join(OUT, stem + ".pdf"), format="pdf",
                bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT, stem + ".png"), format="png", dpi=170,
                bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", stem)


SMOOTH = {"ma3": lambda y: ma(y, 3), "savgol": sg}


def ratio_grid(stem, smooth=None):
    B.apply_pub_style()
    B.apply_grid_style()
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4))
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        form, prompt = CONFIG[name]
        rc = B.ratio_curves(D, TAGS[name], prompt=prompt)
        if rc is None:
            ax.axis("off")
            print("MISSING", name)
            continue
        t, med, lo, hi, n = rc
        med_fit = SMOOTH[smooth](med) if smooth else med
        r = fit_form(form, t, med_fit, nstarts=100)
        variant = {None: "raw", "ma3": "ma3", "savgol": "savgol"}[smooth]
        fits[f"{name} ({variant})"] = dict(
            form=form, prompt=prompt, n=n, tmax=float(t[-1]),
            p=r["p"].tolist(), se=r["se"].tolist(), r2=float(r["r2"]))
        c = B.MODEL_COL[name]
        ax.fill_between(t, np.exp(np.maximum(lo, -20)), np.exp(hi),
                        color=c, alpha=0.18, lw=0)
        ax.plot(t, np.exp(med_fit), color=c, lw=1.6)
        step = max(1, len(t) // 60)
        ax.plot(t[::step], np.exp(med_fit)[::step], "o", color=c, ms=3.0)
        tt = np.linspace(max(t[0], 1), t[-1], 400)
        ax.plot(tt, np.exp(pred(form, np.array(r["p"]), tt)), "k--", lw=1.3)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_yscale("log")
        B.plain_log_y(ax)
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.25)
        ax.text(0.96, 0.06, rf"$R^2={r['r2']:.2f}$", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=R2_FONTSIZE,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                          alpha=0.85))
    handles = [plt.Line2D([0], [0], color="#444444", lw=2.0),
               plt.Line2D([0], [0], color="k", ls="--", lw=1.6)]
    B._shared_legend(fig, handles, ["median (IQR)", "simple fit"], ncol=2, y=1.01,
                     fontsize=16.5)
    fig.supxlabel(r"$t$", y=0.01, fontsize=23)
    fig.supylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$", x=0.01,
                  fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    save(fig, stem)


def field_panel(ax, tag, display, show_legend, show_xlabel):
    for kind, key in (("loop", "loop"), ("replay_loop", "replay_loop")):
        an, _ = B.a_dir_norm(D, tag, kind, long=3000)
        if an is None:
            continue
        tt = B.TOKENS_SAVED(an.shape[1])
        md = np.median(an, axis=0)
        l, h = np.percentile(an, [25, 75], axis=0)
        st = B.MODE_STYLE2[key]
        ax.fill_between(tt, np.maximum(l, 1e-8), h, color=st["color"],
                        alpha=0.14, lw=0)
        ax.plot(tt, md, color=st["color"], ls="-" if key == "loop" else "--",
                lw=1.7, label=st["label"])
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    B.plain_log_y(ax)
    if show_xlabel:
        ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$")
    ax.set_title(f"(a) {display}", loc="left")
    if show_legend:
        ax.legend(loc="upper left")
    ax.grid(True, which="both", alpha=0.25)


def ratio_panel(ax, form, show_median_label, show_xlabel):
    t, med, lo, hi, n = rc
    r = fit_form(form, t, med, nstarts=100)
    ax.fill_between(t, np.exp(np.maximum(lo, -20)), np.exp(hi),
                    color="#2ca02c", alpha=0.15, lw=0)
    ax.plot(t, np.exp(med), color="#2ca02c", lw=1.5,
            label="median ratio" if show_median_label else None)
    tt = np.linspace(max(t[0], 1), t[-1], 400)
    ax.plot(tt, np.exp(pred(form, np.array(r["p"]), tt)), "k--", lw=1.5,
            label=rf"fit, $R^2={r['r2']:.2f}$")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_yscale("log")
    B.plain_log_y(ax)
    if show_xlabel:
        ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$")
    ax.set_title("(b)", loc="left")
    ax.legend(loc="lower right", fontsize=B_LEGEND_FONTSIZE)
    ax.grid(True, which="both", alpha=0.25)
    return r


D = B.load_filtered()
fits = {}

# ---------------------------------------------------------------- per-model grids
ratio_grid("pack_loop_ratio_per_model_linlog")
ratio_grid("pack_loop_ratio_per_model_linlog_smooth3", smooth="ma3")
ratio_grid("pack_loop_ratio_per_model_linlog_savgol", smooth="savgol")

# ---------------------------------------------------------------- two-panel ds15/randqwen
B.apply_pub_style()
for tag, display, form, stem in (
        ("ds15", "DeepSeek-1.5B", "powsat2", "pack_loop_loglog_ds15"),
        ("randqwen", "randQwen", "exp0", "pack_loop_loglog_randqwen")):
    rc = B.ratio_curves(D, tag, long=3000)
    t = rc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    field_panel(axes[0], tag, display, show_legend=True, show_xlabel=True)
    r = ratio_panel(axes[1], form, show_median_label=True, show_xlabel=True)
    fig.tight_layout(w_pad=2.0)
    save(fig, stem)
    fits[display + " (3000)"] = {"raw": dict(
        form=form, prompt=1, n=r["n"], tmax=float(t[-1]),
        p=r["p"].tolist(), se=r["se"].tolist(), r2=float(r["r2"]))}
# ---------------------------------------------------------------- combined two rows
B.apply_pub_style()
fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.9))
for row, (tag, display, form) in enumerate((
        ("ds15", "DeepSeek-1.5B", "powsat2"),
        ("randqwen", "randQwen", "exp0"))):
    rc = B.ratio_curves(D, tag, long=3000)
    t = rc[0]
    bottom = row == 1
    field_panel(axes[row, 0], tag, display, show_legend=False,
                show_xlabel=bottom)
    r = ratio_panel(axes[row, 1], form, show_median_label=False,
                    show_xlabel=bottom)
    fits[display + " (3000, combined)"] = {"raw": dict(
        form=form, prompt=1, n=r["n"], tmax=float(t[-1]),
        p=r["p"].tolist(), se=r["se"].tolist(), r2=float(r["r2"]))}
loop_st = B.MODE_STYLE2["loop"]
replay_st = B.MODE_STYLE2["replay_loop"]
handles = [plt.Line2D([0], [0], color=loop_st["color"], lw=2.0),
           plt.Line2D([0], [0], color=replay_st["color"], ls="--", lw=2.0),
           plt.Line2D([0], [0], color="#2ca02c", lw=2.0)]
B._shared_legend(fig, handles, ["closed loop", "matched replay", "median ratio"],
                 ncol=3, y=1.005, fontsize=14.5)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965), h_pad=1.8, w_pad=2.0)
save(fig, "pack_loop_loglog_ds15_randqwen")

json.dump(fits, open(os.path.join(HERE, "fits_simple.json"), "w"), indent=1)
print("saved fits_simple.json")
