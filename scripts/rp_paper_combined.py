"""Assemble the two combined paper figures with per-panel titles."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chaos_llm.rp.metrics import compute_rqa, pairwise_distance, threshold_matrix  # noqa: E402

SRC = ROOT / "rp_selected_src"
OUT = ROOT / "writing" / "Chaos_in_LLM" / "figures_pdf" / "RP" / "paper_selected"
RR = 0.03

PAIR_ROWS = [
    ("Linguistics", "linguistics_syntax.npz"),
    ("4k prompt p5", "ar_long4k_p5.npz"),
]
VARIETY = [
    ("DeepSeek-1.5B", "softloop_ds15_T0.1_loop.npz"),
    ("Qwen3.5-2B", "softloop_qwen35_T1e-9.npz"),
    ("Mamba-130M", "softloop_mamba130_T1.4_replay.npz"),
    ("randQwen", "softloop_randqwen_T2.0_replay.npz"),
]


def rp(fn: str, layer: str):
    X = np.load(SRC / fn)[f"h_{layer}"].astype(np.float32)
    D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    R, _ = threshold_matrix(D, target_rr=RR, method="quantile", theiler=1)
    m = compute_rqa(R, theiler=1, symmetric=True)
    return R, m


def draw(ax, R, title, letter, title_size=10.5):
    n = R.shape[0]
    ax.imshow(R, cmap="binary", origin="lower", interpolation="nearest",
              extent=(0.5, n + 0.5, 0.5, n + 0.5), aspect="equal", vmin=0, vmax=1)
    ax.set_xlabel("Step $j$", fontsize=11.5)
    ax.set_ylabel("Step $i$", fontsize=11.5)
    ax.set_xticks([1, n])
    ax.set_yticks([1, n])
    ax.tick_params(labelsize=10.3, width=0.6, length=3)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    ax.set_title(title, fontsize=title_size, pad=5)
    ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold")


def main():
    # first vs last, two pairs
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.8))
    letters = iter("abcd")
    for r, (pair_name, fn) in enumerate(PAIR_ROWS):
        for c, layer in enumerate(("first", "last")):
            R, m = rp(fn, layer)
            title = f"{pair_name}\nDET {m['det']:.2f} | LAM {m['lam']:.2f} | TT {m['tt']:.1f}"
            draw(axes[r, c], R, title, next(letters))
    fig.text(0.28, 0.955, "First layer", ha="center", va="center", fontsize=13, fontweight="bold")
    fig.text(0.72, 0.955, "Last layer", ha="center", va="center", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.07, top=0.86, hspace=0.42, wspace=0.26)
    fig.savefig(OUT / "fig_first_last_2pairs.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_first_last_2pairs.png", dpi=180)
    plt.close(fig)

    # last-layer variety, 2x2, model names as titles
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0))
    letters = iter("abcd")
    for ax, (model, fn) in zip(axes.ravel(), VARIETY):
        R, _ = rp(fn, "last")
        draw(ax, R, model, next(letters), title_size=12.5)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.08, top=0.95, hspace=0.30, wspace=0.26)
    fig.savefig(OUT / "fig_last_layer_variety.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_last_layer_variety.png", dpi=180)
    plt.close(fig)
    print("wrote combined figures to", OUT)


if __name__ == "__main__":
    main()
