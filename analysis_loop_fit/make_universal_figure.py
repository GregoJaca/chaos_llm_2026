"""Universal 3-parameter Hill fit for every model (same formula in every panel)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_loop_fit"))
sys.path.insert(0, os.path.join(HERE, "analysis_update"))
from predict import pred
from fitforms import fit_form
from growthwin import growth_window
from pub_style import MODEL_COL, CANONICAL_MODELS

D = os.path.join(HERE, "analysis_loop_fit", "data")
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
z = np.load(os.path.join(D, "phase2_both.npz"))
H1 = json.load(open(os.path.join(HERE, "analysis_loop_fit", "fits_l1600.json")))

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 12.0, "axes.titlesize": 13.0, "axes.labelsize": 14.0,
    "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 8.0,
    "legend.frameon": True, "legend.facecolor": "white", "legend.framealpha": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def plain_log(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, p: f"$10^{{{int(round(np.log10(v)))}}}$"
        if v > 0 and abs(np.log10(v) - round(np.log10(v))) < 1e-9 else (f"{v:.3g}" if v > 0 else "")))
    ax.yaxis.set_minor_formatter(NullFormatter())


fig, axes = plt.subplots(3, 4, figsize=(16.0, 10.6))
rows = []
for ax, model in zip(axes.flat, CANONICAL_MODELS):
    key = model + "__L1600"
    t = z[key + "__t"].astype(float)
    y, lo, hi = (z[key + "__med"].astype(float), z[key + "__lo"].astype(float),
                 z[key + "__hi"].astype(float))
    fits = {f["name"]: f for f in H1[key]["fits"]}
    h = fits["hill1"]
    p = np.array(h["p"])
    col = MODEL_COL.get(model, "#2ca02c")
    ax.fill_between(t, np.exp(lo), np.exp(hi), color=col, alpha=0.15, lw=0)
    ax.plot(t, np.exp(y), color=col, lw=1.2, label="median (IQR)")
    ax.plot(t, np.exp(pred("hill1", p, t)), "k--", lw=1.6,
            label=rf"Hill, $R^2$={h['r2']:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log"); plain_log(ax)
    ax.set_xlabel(r"token $t$"); ax.set_ylabel(r"$a_{\rm closed}/a_{\rm replay}$")
    ax.set_title(model)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.6, handlelength=1.7, borderaxespad=0.3)
    tcut, P, t95 = growth_window(t, y)
    m = t <= tcut
    g = fit_form("hill1", t[m], y[m], nstarts=60)
    rows.append(dict(model=model, A=p[0], tau=p[1], beta=p[2], r2=h["r2"],
                     r2g=g["r2"], tcut=tcut, k=4))

handles = [Line2D([0], [0], color="#555555", lw=2.0),
           Line2D([0], [0], color="k", ls="--", lw=1.8)]
fig.legend(handles, ["median over directions (IQR band)", "universal Hill fit"],
           loc="upper center", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.005))
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6, w_pad=0.5)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fit_ratio_per_model_universal_hill.{ext}"), dpi=160,
                bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

lines = ["# Universal 3-parameter Hill fit", "",
         r"$L(t)=A(t-1)^\beta/[\tau^\beta+(t-1)^\beta]$ fitted to every model (same form).", "",
         "| model | A (nats) | tau (tokens) | beta | R2 | R2g | t_cut |",
         "|---|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    lines.append(f"| {r['model']} | {r['A']:.3g} | {r['tau']:.3g} | {r['beta']:.3g} | "
                 f"{r['r2']:.4f} | {r['r2g']:.4f} | {r['tcut']:.0f} |")
open(os.path.join(OUT, "fit_table_universal_hill.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
