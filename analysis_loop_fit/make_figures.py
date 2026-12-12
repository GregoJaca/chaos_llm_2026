"""Final publication figures for the loop-ratio fits (PDF + PNG preview)."""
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
from pub_style import MODEL_COL, CANONICAL_MODELS

D = os.path.join(HERE, "analysis_loop_fit", "data")
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
os.makedirs(OUT, exist_ok=True)
z = np.load(os.path.join(D, "phase2_both.npz"))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 12.0, "axes.titlesize": 13.0, "axes.labelsize": 14.0,
    "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 9.0,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

NICE = {"hill1": "Hill (3 par.)", "hill2": "two-channel Hill (5 par.)",
        "hill2b": "two-channel Hill (6 par.)", "powsat2": "saturating power law (2 par.)",
        "hill_creep": "Hill + creep (4 par.)", "hill2_fix20": "two-step Hill (4 par.)",
        "rise_decay": "rise + slow decay (4 par.)"}


def plain_log(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, p: f"$10^{{{int(round(np.log10(v)))}}}$"
        if v > 0 and abs(np.log10(v) - round(np.log10(v))) < 1e-9 else (f"{v:.3g}" if v > 0 else "")))
    ax.yaxis.set_minor_formatter(NullFormatter())


def panel(ax, key, which, clipped, logx, show_legend=True):
    rec = F[key]
    model = rec["model"]
    t = z[key + "__t"].astype(float)
    if which == "ratio":
        y, lo, hi = (z[key + "__med"].astype(float), z[key + "__lo"].astype(float),
                     z[key + "__hi"].astype(float))
        ylab = r"$a_{\mathrm{closed}}/a_{\mathrm{replay}}$"
        r = rec["ratio"]
        col = MODEL_COL.get(model, "#2ca02c")
    else:
        y, lo, hi = (np.log(np.maximum(z[key + "__medc"].astype(float), 1e-30)),
                     np.log(np.maximum(z[key + "__loc"].astype(float), 1e-30)),
                     np.log(np.maximum(z[key + "__hic"].astype(float), 1e-30)))
        ylab = r"$\|\delta h_L(t)\|/\|\delta h_L(1)\|$"
        r = rec["closed"]
        col = "#1f77b4"

    if clipped:
        tcut = rec["ratio"]["tcut"]
        m = t <= tcut
        fitrec = r.get("growth", r)
        r2 = fitrec["r2"]
        tags = " (growth window)"
    else:
        m = np.ones_like(t, bool)
        fitrec = r
        r2 = r["r2"]
        tags = ""

    ax.fill_between(t[m], np.exp(lo[m]), np.exp(hi[m]), color=col, alpha=0.15, lw=0)
    ax.plot(t[m], np.exp(y[m]), color=col, lw=1.2, label="median (IQR)")
    tt = np.linspace(1, t[m][-1], 600)
    ax.plot(tt, np.exp(pred(fitrec["name"], np.array(fitrec["p"]), tt)), "k--", lw=1.6,
            label=f"{NICE.get(fitrec['name'], fitrec['name'])}, $R^2$={r2:.3f}")
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log(ax)
    ax.set_title(model.replace("-", "\u2011") if False else model)
    ax.grid(True, which="both", alpha=0.45)
    ax.set_xlabel(r"token $t$")
    ax.set_ylabel(ylab)
    if show_legend:
        ax.legend(loc="lower right", fontsize=7.8, handlelength=1.7, borderaxespad=0.3,
                  frameon=True, facecolor="white", framealpha=0.9, edgecolor="0.85")
    return r2


def grid(which, clipped, logx, stem, note=None):
    fig, axes = plt.subplots(3, 4, figsize=(16.0, 10.6))
    for ax, model in zip(axes.flat, CANONICAL_MODELS):
        key = model + "__L1600"
        panel(ax, key, which, clipped, logx)
    for j in range(len(CANONICAL_MODELS), len(axes.flat)):
        axes.flat[j].axis("off")
    handles = [Line2D([0], [0], color="#555555", lw=2.0),
               Line2D([0], [0], color="k", ls="--", lw=1.8)]
    fig.legend(handles, ["median over directions (IQR band)", "selected fit"],
               loc="upper center", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.005))
    if note:
        fig.suptitle(note, y=1.035, fontsize=13.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6, w_pad=0.5)
    for ext, fmt in (("pdf", "pdf"), ("png", "png")):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, format=fmt, dpi=160, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", stem)


# 1-2. ratio, full and growth window, log-x and lin-x
grid("ratio", False, True, "fit_ratio_per_model_loglog")
grid("ratio", False, False, "fit_ratio_per_model_linlog")
grid("ratio", True, True, "fit_ratio_growth_per_model_loglog")
grid("ratio", True, False, "fit_ratio_growth_per_model_linlog")

# 3. closed loop full
grid("closed", False, True, "fit_closed_per_model_loglog")
grid("closed", False, False, "fit_closed_per_model_linlog")

# 4. one-model detailed ds15 (two panels, like pack_loop_loglog_ds15)
for camp in ("L1600", "L3000"):
    key = "DeepSeek-1.5B__" + camp
    if key not in F:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))
    panel(axes[0], key, "closed", False, True, show_legend=False)
    t = z[key + "__t"].astype(float)
    mr = z[key + "__medr"].astype(float)
    lr_, hr_ = z[key + "__lor"].astype(float), z[key + "__hir"].astype(float)
    axes[0].fill_between(t, lr_, hr_, color="#7f7f7f", alpha=0.12, lw=0)
    axes[0].plot(t, mr, color="#7f7f7f", ls="--", lw=1.3, label="replay (network only)")
    mc = z[key + "__medc"].astype(float)
    axes[0].set_ylim(max(0.1, 0.65 * np.nanmin(mr)), 1.5 * np.nanmax(mc))
    rfit = F[key]["closed"]
    handles = [Line2D([0], [0], color="#1f77b4", lw=1.6),
               Line2D([0], [0], color="#7f7f7f", ls="--", lw=1.4),
               Line2D([0], [0], color="k", ls="--", lw=1.6)]
    labels = ["closed loop (IQR)", "replay (network only)",
              f"{NICE.get(rfit['name'], rfit['name'])}, $R^2$={rfit['r2']:.3f}"]
    axes[0].legend(handles, labels, loc="lower right", fontsize=8, frameon=True,
                   facecolor="white", framealpha=0.9, edgecolor="0.85")
    panel(axes[1], key, "ratio", False, True, show_legend=True)
    for ax, tt in ((axes[0], f"(a) DeepSeek-1.5B, {camp}"),
                   (axes[1], "(b) closed/replay ratio")):
        ax.set_title("", loc="center")
        ax.set_title(tt, loc="left")
    fig.tight_layout(w_pad=2.0)
    for ext, fmt in (("pdf", "pdf"), ("png", "png")):
        fig.savefig(os.path.join(OUT, f"fit_loop_loglog_ds15_{camp}.{ext}"),
                    format=fmt, dpi=160, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote ds15", camp)

print("done")
