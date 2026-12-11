"""Rebuild the four legacy DeepSeek thesis figures as legible vector PDFs.

These figures were originally PNG wraps of plots produced in
``TDK_LLM/runs_aug`` on x11 (~May 2026).  This script reads the *same*
analyzed pickles and reproduces the same curves, but draws them at
publication typography.  No data values or labels are changed.

The pickles are not in git (``*.pkl``); fetch them from x11:

    mkdir -p _tmp/legacy_data
    scp x11:~/LLM/TDK_LLM/runs_aug/results_jacobians/analyzed_jacobians.pkl _tmp/legacy_data/
    scp x11:~/LLM/TDK_LLM/runs_aug/results_jacobians/analyzed_jacobians_attn.pkl _tmp/legacy_data/
    scp x11:~/LLM/TDK_LLM/runs_aug/results_perturbations_OLD/analyzed_data.pkl _tmp/legacy_data/analyzed_data_OLD.pkl

Then:

    python analysis_update/rebuild_legacy_figures.py

Outputs (overwrites) the paper PDFs in writing/Chaos_in_LLM/figures/ and
PNG previews in _tmp/fig_preview/.

Notes on exact source choices, verified against the original PNGs:
  * MLP/attention curves use the ``median`` statistic (plotting metric in
    jacobian_config.yaml) over all prompts.
  * MFT comparison always uses ``mean`` (as in plot_jacobians.py).
  * The perturbation scaling figure uses the OLD analysis with 13 radii;
    results_perturbations/analyzed_data.pkl only has 2 radii.
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_FIGDIR = os.path.join(HERE, "writing", "Chaos_in_LLM", "figures")
PREVIEW_DIR = os.path.join(HERE, "_tmp", "fig_preview")
DEFAULT_DATA_DIR = os.path.join(HERE, "_tmp", "legacy_data")

# Each panel is displayed at 0.48\linewidth in the paper (~3.3 in), so a
# 6-in-wide figure is scaled by ~0.55.  The sizes below print at ~8-11 pt.
BASE_FS = 17.0
LABEL_FS = 20.5
TICK_FS = 16.0
LEGEND_FS = 15.0
FIGSIZE = (6.0, 4.3)
EPS = 1e-15

MLP_COLORS = {"spectral_norms": "darkred", "lambda_true": "navy"}
ATTN_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "font.size": BASE_FS,
        "axes.labelsize": LABEL_FS,
        "xtick.labelsize": TICK_FS,
        "ytick.labelsize": TICK_FS,
        "legend.fontsize": LEGEND_FS,
        "legend.frameon": False,
        "legend.handlelength": 1.7,
        "legend.borderaxespad": 0.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "grid.color": "#dddddd",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _axes(figsize=FIGSIZE):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.165, top=0.965)
    return fig, ax


def _log_y(ax) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.4)
    ax.grid(True, which="minor", alpha=0.18)


def _finish(fig, ax, xlabel, ylabel, stem, xlog=False, ylog=False):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlog:
        ax.set_xscale("log")
        ax.grid(True, which="major", alpha=0.4)
        ax.grid(True, which="minor", alpha=0.18)
    if ylog:
        _log_y(ax)
    os.makedirs(PAPER_FIGDIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    pdf = os.path.join(PAPER_FIGDIR, f"{stem}.pdf")
    fig.savefig(pdf, format="pdf")
    fig.savefig(os.path.join(PREVIEW_DIR, f"{stem}.png"), format="png", dpi=150)
    plt.close(fig)
    print(f"wrote {stem}.pdf")


def _bands(ax, layers, md, color, log_y=True):
    p10 = np.asarray(md["p10"], float)
    p90 = np.asarray(md["p90"], float)
    p25 = np.asarray(md["p25"], float)
    p75 = np.asarray(md["p75"], float)
    if log_y:
        p10 = np.maximum(EPS, p10)
        p90 = np.maximum(EPS, p90)
        p25 = np.maximum(EPS, p25)
        p75 = np.maximum(EPS, p75)
    ax.fill_between(layers, p10, p90, color=color, alpha=0.10, linewidth=0)
    ax.fill_between(layers, p25, p75, color=color, alpha=0.20, linewidth=0)


def plot_mlp_jacobian(mlp, out_stem="mlp_jacobian_layers"):
    g = mlp["data"]["jacobian_base_aggregated"]
    layers = np.asarray(g["spectral_norms"]["layers"])
    fig, ax = _axes()

    for name, label in (("spectral_norms", r"$\|\mathbf{J}\|_2$"),
                        ("lambda_true", r"$\bar{\lambda}_{\mathrm{true}}$")):
        md = g[name]
        color = MLP_COLORS[name]
        _bands(ax, layers, md, color, log_y=True)
        ax.plot(layers, md["median"], color=color, marker="o", markersize=4.5,
                linewidth=2.2, label=label, zorder=3)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.6,
               label="Neutral Boundary", zorder=2)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower right", fontsize=LEGEND_FS)
    _finish(fig, ax, "Layer", "Value", out_stem, ylog=True)


def plot_mft_comparison(mlp, out_stem="mlp_mft_comparison"):
    g = mlp["data"]["jacobian_base_aggregated"]
    layers = np.asarray(g["lambda_true"]["layers"])

    y_true = np.asarray(g["lambda_true"]["mean"], float)
    w_gate = np.asarray(g["W_gate_scaled_F2"]["mean"], float)
    w_up = np.asarray(g["W_up_scaled_F2"]["mean"], float)
    w_down = np.asarray(g["W_down_scaled_F2"]["mean"], float)
    mean_s = np.asarray(g["S_x_sq_mean"]["mean"], float)
    mean_d = np.asarray(g["D_x_sq_mean"]["mean"], float)
    y_pred = w_down * ((w_gate * mean_d) + (w_up * mean_s))

    has_raw = ("raw" in g["S_x_sq_mean"] and "raw" in g["D_x_sq_mean"])
    p10_pred = p25_pred = p75_pred = p90_pred = None
    if has_raw:
        cols = []
        for i in range(len(layers)):
            s_raw = np.asarray(g["S_x_sq_mean"]["raw"][i], float)
            d_raw = np.asarray(g["D_x_sq_mean"]["raw"][i], float)
            n = min(len(s_raw), len(d_raw))
            pred = w_down[i] * (w_gate[i] * d_raw[:n] + w_up[i] * s_raw[:n])
            cols.append(np.percentile(pred, [10, 25, 75, 90]))
        p10_pred, p25_pred, p75_pred, p90_pred = np.asarray(cols).T

    fig, ax = _axes()

    # Empirical fan (exactly as in plot_jacobians.py), drawn beneath the lines.
    _bands(ax, layers, g["lambda_true"], "b", log_y=True)
    if has_raw:
        ax.fill_between(layers, np.maximum(EPS, p10_pred), p90_pred,
                        color="r", alpha=0.08, linewidth=0)
        ax.fill_between(layers, np.maximum(EPS, p25_pred), p75_pred,
                        color="r", alpha=0.15, linewidth=0)

    ax.plot(layers, y_true, color="b", marker="o", markersize=5,
            linewidth=2.2, label="Empirical", zorder=3)
    ax.plot(layers, y_pred, color="r", marker="s", markersize=5,
            linestyle="--", linewidth=2.2, label="Mean Field", zorder=3)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.6,
               label="Neutral Boundary", zorder=2)

    ax.legend(loc="lower right", fontsize=LEGEND_FS)
    _finish(fig, ax, "Layer", r"$\bar{\lambda}$", out_stem, ylog=True)


def plot_attn_jacobian(attn, out_stem="attn_jacobian_layers"):
    key = "jacobian_base_N-10-50-100-500-1000-3000_aggregated"
    g = attn["data"][key]
    ns = list(attn["found_N_list"])

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.15, top=0.83)

    handles = []
    for i, n in enumerate(ns):
        name = f"attn_spectral_norm_N-{n}"
        if name not in g:
            continue
        md = g[name]
        layers = np.asarray(md["layers"])
        color = ATTN_COLORS[i % len(ATTN_COLORS)]
        _bands(ax, layers, md, color, log_y=True)
        line, = ax.plot(layers, md["median"], color=color, marker="o",
                        markersize=4.5, linewidth=2.2, label=f"N = {n}", zorder=3)
        handles.append(line)

    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.6, zorder=2)

    _log_y(ax)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$\|\mathbf{J}_{\mathrm{attn}}\|_2$")

    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False,
               fontsize=14.0, columnspacing=0.7, handletextpad=0.30,
               handlelength=1.2)

    os.makedirs(PAPER_FIGDIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    fig.savefig(os.path.join(PAPER_FIGDIR, f"{out_stem}.pdf"), format="pdf")
    fig.savefig(os.path.join(PREVIEW_DIR, f"{out_stem}.png"), format="png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_stem}.pdf")


def plot_perturb_scaling(pert, out_stem="perturb_scaling_r"):
    data = pert["data"]
    agg_key = "single_token_perturb_all_aggregated"
    g = data[agg_key]

    x_agg = np.array(sorted(g.keys()))
    y_agg = np.array([
        np.mean(np.asarray(g[r]["median"])[
            (np.asarray(g[r]["layers"]) >= 2) & (np.asarray(g[r]["layers"]) <= 25)
        ])
        for r in x_agg
    ])

    prompt_keys = [k for k in data
                   if k.startswith("single_token_perturb_all")
                   and not k.endswith("_aggregated")]
    cmap = plt.cm.rainbow(np.linspace(0, 1, len(prompt_keys)))

    fig, ax = _axes()
    for idx, pk in enumerate(prompt_keys):
        rd = data[pk]
        xs, ys = [], []
        for r in sorted(rd.keys()):
            lay = np.asarray(rd[r]["layers"])
            m = (lay >= 2) & (lay <= 25)
            if not np.any(m):
                continue
            xs.append(r)
            ys.append(np.mean(np.asarray(rd[r]["median"])[m]))
        ax.plot(xs, ys, color=cmap[idx], alpha=0.30, linewidth=1.5, zorder=1)

    ax.plot(x_agg, y_agg, color="black", marker="o", markersize=6,
            linewidth=2.6, zorder=3)

    legend_elements = [
        Line2D([0], [0], color="black", linewidth=2.6, marker="o",
               label="Aggregated Mean"),
        Line2D([0], [0], color="gray", linewidth=1.5, alpha=0.5,
               label="Individual Prompts"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=LEGEND_FS)

    _finish(fig, ax, "Perturbation", "Average Distance", out_stem,
            xlog=True, ylog=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = ap.parse_args()

    paths = {
        "mlp": os.path.join(args.data_dir, "analyzed_jacobians.pkl"),
        "attn": os.path.join(args.data_dir, "analyzed_jacobians_attn.pkl"),
        "pert": os.path.join(args.data_dir, "analyzed_data_OLD.pkl"),
    }
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise SystemExit(
            "missing analyzed data:\n  " + "\n  ".join(missing) +
            "\nCopy the pickles from x11 (see module docstring)."
        )

    apply_style()
    with open(paths["mlp"], "rb") as f:
        mlp = pickle.load(f)
    with open(paths["attn"], "rb") as f:
        attn = pickle.load(f)
    with open(paths["pert"], "rb") as f:
        pert = pickle.load(f)

    plot_mlp_jacobian(mlp)
    plot_mft_comparison(mlp)
    plot_attn_jacobian(attn)
    plot_perturb_scaling(pert)


if __name__ == "__main__":
    main()
