"""Generate the selected paper RP panels (vector PDF) and their RQA table.

Each panel carries a short title (model name, or DET/LAM/TT).  Black/white,
no colour, no guide lines.
"""
from __future__ import annotations

import csv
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
FS_LABEL = 11.5
FS_TICK = 10.3

PAIRS = [
    ("A_linguistics", "linguistics_syntax.npz", "Linguistics/syntax"),
    ("B_long4k_p5", "ar_long4k_p5.npz", "4k prompt p5"),
    ("C_replay_T01", "softloop_ds15_T0.1_replay.npz", "Replay T=0.1"),
    ("D_pecs", "pecs_interstellar_propulsion_review.npz", "PECs"),
]
VARIETY = [
    ("V1_ds15_T01_loop", "softloop_ds15_T0.1_loop.npz", "DeepSeek-1.5B"),
    ("V2_qwen35_T1e9_loop", "softloop_qwen35_T1e-9.npz", "Qwen3.5-2B"),
    ("V3_mamba130_T14_replay", "softloop_mamba130_T1.4_replay.npz", "Mamba-130M"),
    ("V4_randqwen_T2_replay", "softloop_randqwen_T2.0_replay.npz", "randQwen"),
]


def _style(ax, R: np.ndarray, title: str | None = None) -> None:
    n = R.shape[0]
    ax.imshow(R, cmap="binary", origin="lower", interpolation="nearest",
              extent=(0.5, n + 0.5, 0.5, n + 0.5), aspect="equal", vmin=0, vmax=1)
    ax.set_xlabel("Step $j$", fontsize=FS_LABEL)
    ax.set_ylabel("Step $i$", fontsize=FS_LABEL)
    ax.set_xticks([1, n])
    ax.set_yticks([1, n])
    ax.tick_params(labelsize=FS_TICK, width=0.6, length=3)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    if title:
        ax.set_title(title, fontsize=FS_LABEL, pad=4)


def _compute(fn: str, layer: str, rr: float):
    X = np.load(SRC / fn)[f"h_{layer}"].astype(np.float32)
    D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    R, info = threshold_matrix(D, target_rr=rr, method="quantile", theiler=1)
    m = compute_rqa(R, theiler=1, symmetric=True)
    return R, info, m, X.shape[0]


def save_single(R, path, title):
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    _style(ax, R, title)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, format="pdf", bbox_inches="tight", dpi=800)
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for rr in RRS:
        tag = f"rr{rr:.2f}".replace(".", "")
        outdir = OUT / tag
        outdir.mkdir(parents=True, exist_ok=True)
        for pid, fn, desc in PAIRS:
            for layer in ("first", "last"):
                R, info, m, n = _compute(fn, layer, rr)
                title = f"DET {m['det']:.2f} | LAM {m['lam']:.2f} | TT {m['tt']:.1f}"
                save_single(R, outdir / f"{pid}_{layer}.pdf", title)
                rows.append(dict(rr=rr, item=pid, description=desc, layer=layer,
                                 N=n, eps=info["eps"], rr_actual=m["rr"],
                                 det=m["det"], lam=m["lam"], tt=m["tt"],
                                 l_mean=m["l_mean"], l_max=m["l_max"],
                                 entr=m["entr"], n_diag=int(m["n_diag_lines"])))
                print(f"rr={rr:.2f} {pid:24s} {layer:5s} N={n:4d} DET={m['det']:.3f} LAM={m['lam']:.3f} TT={m['tt']:.2f}")
        for pid, fn, model in VARIETY:
            for layer in ("first", "last"):
                R, info, m, n = _compute(fn, layer, rr)
                save_single(R, outdir / f"{pid}_{layer}.pdf", model)
                rows.append(dict(rr=rr, item=pid, description=model, layer=layer,
                                 N=n, eps=info["eps"], rr_actual=m["rr"],
                                 det=m["det"], lam=m["lam"], tt=m["tt"],
                                 l_mean=m["l_mean"], l_max=m["l_max"],
                                 entr=m["entr"], n_diag=int(m["n_diag_lines"])))
                print(f"rr={rr:.2f} {pid:24s} {layer:5s} N={n:4d} DET={m['det']:.3f} LAM={m['lam']:.3f} TT={m['tt']:.2f}")
    csv_path = TAB / "selected_rqa.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
