"""Generate the selected paper RP panels (simple, vector PDF) and their RQA table.

Usage: python scripts/rp_paper_figures.py
Outputs:
  writing/Chaos_in_LLM/figures_pdf/RP/paper_selected/rr003/*.pdf
  writing/Chaos_in_LLM/figures_pdf/RP/paper_selected/rr030/*.pdf
  results/rp_paper/selected_rqa.csv
"""
from __future__ import annotations

import csv
import os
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
TAB = ROOT / "results" / "rp_paper"
RRS = [0.03, 0.30]

# (id, filename, short description)
PAIRS = [
    ("A_linguistics", "linguistics_syntax.npz", "AR greedy, linguistics/syntax"),
    ("B_long4k_p5", "ar_long4k_p5.npz", "AR greedy, 4k prompt p5"),
    ("C_replay_T01", "softloop_ds15_T0.1_replay.npz", "Replay, T=0.1"),
    ("D_pecs", "pecs_interstellar_propulsion_review.npz", "AR PECs, interstellar propulsion"),
]
VARIETY = [
    ("V1_ds15_T2_replay", "softloop_ds15_T2.0_replay.npz", "DeepSeek-1.5B replay, T=2.0"),
    ("V2_qwen35_T1e9_loop", "softloop_qwen35_T1e-9.npz", "Qwen3.5-2B closed loop, T=1e-9"),
    ("V3_mamba130_T14_replay", "softloop_mamba130_T1.4_replay.npz", "Mamba-130M replay, T=1.4"),
    ("V4_randqwen_T2_replay", "softloop_randqwen_T2.0_replay.npz", "randQwen replay, T=2.0"),
]


def _simple_rp(ax, R: np.ndarray, n: int) -> None:
    ax.imshow(
        R,
        cmap="binary",
        origin="lower",
        interpolation="nearest",
        extent=(0.5, n + 0.5, 0.5, n + 0.5),
        aspect="equal",
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Step $j$", fontsize=10)
    ax.set_ylabel("Step $i$", fontsize=10)
    ax.set_xticks([1, n])
    ax.set_yticks([1, n])
    ax.tick_params(labelsize=9, width=0.6, length=3)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def save_single(R: np.ndarray, path: Path) -> None:
    n = R.shape[0]
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    _simple_rp(ax, R, n)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for rr in RRS:
        # 0.03 -> "rr003", 0.30 -> "rr030"
        tag = f"rr{rr:.2f}".replace(".", "")
        outdir = OUT / tag
        outdir.mkdir(parents=True, exist_ok=True)
        for pid, fn, desc in PAIRS + VARIETY:
            d = np.load(SRC / fn)
            for layer in ("first", "last"):
                X = d[f"h_{layer}"].astype(np.float32)
                D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
                R, info = threshold_matrix(D, target_rr=rr, method="quantile", theiler=1)
                m = compute_rqa(R, theiler=1, symmetric=True)
                save_single(R, outdir / f"{pid}_{layer}.pdf")
                rows.append(
                    dict(
                        rr=rr, item=pid, description=desc, layer=layer,
                        N=X.shape[0], eps=info["eps"], rr_actual=m["rr"],
                        det=m["det"], lam=m["lam"], tt=m["tt"],
                        l_mean=m["l_mean"], l_max=m["l_max"],
                        entr=m["entr"], n_diag=int(m["n_diag_lines"]),
                    )
                )
                print(f"rr={rr:.2f} {pid:24s} {layer:5s} N={X.shape[0]:4d} "
                      f"DET={m['det']:.3f} LAM={m['lam']:.3f} TT={m['tt']:.2f}")
    csv_path = TAB / "selected_rqa.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
