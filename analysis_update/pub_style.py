"""Unified publication-grade matplotlib style, model order, and color system."""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_FIGDIR = os.path.join(HERE, "writing", "Chaos_in_LLM", "figures")
PREVIEW_DIR = os.path.join(HERE, "_tmp", "fig_preview")
os.makedirs(PAPER_FIGDIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

# Canonical model order across every multi-model figure:
#   small/medium trained -> large trained -> controls
CANONICAL_MODELS = [
    "DeepSeek-1.5B",
    "Qwen2.5-3B",
    "Qwen3-4B",
    "Qwen3.5-2B",
    "Phi-4-mini",
    "DeepSeek-14B",
    "Qwen3-14B",
    "Qwen3.5-9B",
    "Phi-4",
    "Mamba-130m",
    "Pythia-410m",
    "randQwen",
]

CONTROLS = {"Mamba-130m", "Pythia-410m", "randQwen"}

MODEL_COL = {
    "DeepSeek-1.5B": "#1f77b4",
    "Qwen2.5-3B":    "#d661a8",
    "Qwen3-4B":      "#ff7f0e",
    "Qwen3.5-2B":    "#9e9e00",
    "Phi-4-mini":    "#0099aa",
    "DeepSeek-14B":  "#08306b",
    "Qwen3-14B":     "#8c564b",
    "Qwen3.5-9B":    "#2ca02c",
    "Phi-4":         "#9467bd",
    "Mamba-130m":    "#555555",
    "Pythia-410m":   "#888888",
    "randQwen":      "#111111",
}

MODE_STYLE = {
    "ar":     {"color": "#1f77b4", "ls": "-",  "marker": "o", "label": "independent AR"},
    "loop":   {"color": "#d62728", "ls": "-",  "marker": "o", "label": "closed loop"},
    "crn":    {"color": "#2ca02c", "ls": "--", "marker": "^", "label": "CRN"},
    "replay": {"color": "#4d5560", "ls": "--", "marker": "s", "label": "replay"},
}

LAYER_COLS_4 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
LAYER_COLS_3 = ["#1f77b4", "#ff7f0e", "#d62728"]


def apply_pub_style():
    """Configure matplotlib rcParams for clean AIP/APS journal PDFs."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 15.0,
        "axes.titlesize": 16.5,
        "axes.titlepad": 6.0,
        "axes.labelsize": 20.0,
        "xtick.labelsize": 14.5,
        "ytick.labelsize": 14.5,
        "legend.fontsize": 14.5,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "grid.color": "#e0e0e0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def apply_grid_style():
    """Larger typography for multi-panel grids, matching the loglog reference
    figure's effective font sizes at print width. Call apply_pub_style()
    afterwards to restore the reference sizes (loglog, self-regulation)."""
    plt.rcParams.update({
        "font.size": 16.5,
        "axes.titlesize": 19.0,
        "axes.labelsize": 23.0,
        "xtick.labelsize": 16.5,
        "ytick.labelsize": 16.5,
        "legend.fontsize": 16.5,
    })


def save_pub(fig, stem, preview=True):
    """Save vector PDF to writing/Chaos_in_LLM/figures/<stem>.pdf and optional PNG preview."""
    pdf_path = os.path.join(PAPER_FIGDIR, f"{stem}.pdf")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    if preview:
        png_path = os.path.join(PREVIEW_DIR, f"{stem}.png")
        fig.savefig(png_path, format="png", dpi=150, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"wrote {stem}.pdf")
    return pdf_path
