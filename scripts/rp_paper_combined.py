"""Assemble the two combined paper figures from the selected trajectories."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chaos_llm.rp.metrics import pairwise_distance, threshold_matrix  # noqa: E402

SRC = ROOT / "rp_selected_src"
OUT = ROOT / "writing" / "Chaos_in_LLM" / "figures_pdf" / "RP" / "paper_selected"
RR = 0.03

PAIR_ROWS = [
    ("A_linguistics", "linguistics_syntax.npz"),
    ("B_long4k_p5", "ar_long4k_p5.npz"),
]
VARIETY = [
    ("V1_ds15_T2_replay", "softloop_ds15_T2.0_replay.npz"),
    ("V2_qwen35_T1e9_loop", "softloop_qwen35_T1e-9.npz"),
    ("V3_mamba130_T14_replay", "softloop_mamba130_T1.4_replay.npz"),
    ("V4_randqwen_T2_replay", "softloop_randqwen_T2.0_replay.npz"),
]


def rp(fn: str, layer: str) -> np.ndarray:
    X = np.load(SRC / fn)[f"h_{layer}"].astype(np.float32)
    D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    R, _ = threshold_matrix(D, target_rr=RR, method="quantile", theiler=1)
    return R


def draw(ax, R: np.ndarray, letter: str) -> None:
    n = R.shape[0]
    ax.imshow(R, cmap="binary", origin="lower", interpolation="nearest",
              extent=(0.5, n + 0.5, 0.5, n + 0.5), aspect="equal", vmin=0, vmax=1)
    ax.set_xlabel("Step $j$", fontsize=9)
    ax.set_ylabel("Step $i$", fontsize=9)
    ax.set_xticks([1, n])
    ax.set_yticks([1, n])
    ax.tick_params(labelsize=8, width=0.5, length=2.5)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold")


def main() -> None:
    # first vs last, 2 pairs
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4))
    letters = iter("abcd")
    for r, (_, fn) in enumerate(PAIR_ROWS):
        for c, layer in enumerate(("first", "last")):
            draw(axes[r, c], rp(fn, layer), next(letters))
    fig.tight_layout(pad=0.4, h_pad=0.7, w_pad=0.5)
    fig.savefig(OUT / "fig_first_last_2pairs.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_first_last_2pairs.png", dpi=180)
    plt.close(fig)

    # last-layer variety, 2x2
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4))
    letters = iter("abcd")
    for ax, (_, fn) in zip(axes.ravel(), VARIETY):
        draw(ax, rp(fn, "last"), next(letters))
    fig.tight_layout(pad=0.4, h_pad=0.7, w_pad=0.5)
    fig.savefig(OUT / "fig_last_layer_variety.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_last_layer_variety.png", dpi=180)
    plt.close(fig)
    print("wrote combined figures to", OUT)


if __name__ == "__main__":
    main()
