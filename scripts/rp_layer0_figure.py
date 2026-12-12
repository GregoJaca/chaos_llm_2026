"""Layer-0 vs last-layer companion to fig_first_last_2pairs.pdf."""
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
ROWS = [
    ("linguistics_syntax.npz", "layer0_linguistics.npz"),
    ("pecs_interstellar_propulsion_review.npz", "layer0_pecs.npz"),
]


def rq(X, rr=RR):
    D = pairwise_distance(X.astype(np.float32), metric="cosine", compute_dtype=np.float32)
    R, _ = threshold_matrix(D, target_rr=rr, method="quantile", theiler=1)
    m = compute_rqa(R, theiler=1, symmetric=True)
    return R, m


def draw(ax, R, title, letter):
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
    ax.set_title(title, fontsize=10.5, pad=5)
    ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold")


fig, axes = plt.subplots(2, 2, figsize=(7.0, 7.0))
letters = iter("abcd")
for r, (gen_file, l0_file) in enumerate(ROWS):
    gen = np.load(SRC / gen_file)
    l0 = np.load(SRC / l0_file)
    for c, (X, layer) in enumerate([(l0["h_layer0"], "layer0"), (gen["h_last"], "last")]):
        R, m = rq(X)
        title = f"DET {m['det']:.2f} | LAM {m['lam']:.2f} | TT {m['tt']:.1f}"
        draw(axes[r, c], R, title, next(letters))
        print(gen_file, layer, R.shape[0], f"DET {m['det']:.3f} LAM {m['lam']:.3f} TT {m['tt']:.2f}")
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.07, top=0.95, hspace=0.34, wspace=0.26)
fig.savefig(OUT / "fig_first_last_2pairs_layer0_layerlast.pdf", format="pdf", bbox_inches="tight", dpi=600)
fig.savefig(OUT / "fig_first_last_2pairs_layer0_layerlast.png", dpi=180)
plt.close(fig)
print("wrote", OUT / "fig_first_last_2pairs_layer0_layerlast.pdf")
