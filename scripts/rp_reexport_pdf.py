"""Helper script to re-export any cataloged RP from rp_catalog.json directly as vector PDF."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chaos_llm.rp.metrics import pairwise_distance, threshold_matrix


def export_record_to_pdf(rec: dict, out_pdf: str) -> None:
    src = os.path.join(REPO_ROOT, rec["source_file"])
    if src.endswith(".npy"):
        D = np.load(src).astype(np.float32)
    else:
        d = np.load(src, allow_pickle=True)
        layer_k = "h_first" if rec["layer"] == "first" else "h_last"
        X = d[layer_k]
        if X.ndim == 3:
            X = X[0]
        N = int(rec["N"])
        D = pairwise_distance(X[:N], metric=rec.get("metric", "cosine"))

    R, info = threshold_matrix(D, target_rr=float(rec["target_rr"]), method="quantile", theiler=1)
    fig = Figure(figsize=(5.5, 5.5), facecolor="white")
    FigureCanvasPdf(fig)
    ax = fig.add_subplot(111)
    ax.imshow(R, cmap="binary", vmin=0, vmax=1, origin="lower", aspect="equal", interpolation="nearest")
    ax.set_xlabel("Token / Step j", fontsize=11)
    ax.set_ylabel("Token / Step i", fontsize=11)
    ax.set_title(f"{rec['model']} | {rec['mode']} | {rec['prompt']} | {rec['layer']}\nRR={rec['rr']:.3f} DET={rec['det']:.2f} LAM={rec['lam']:.2f}", fontsize=10)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-id", required=True)
    ap.add_argument("--out-pdf", required=True)
    args = ap.parse_args()
    cat = json.load(open(os.path.join(REPO_ROOT, "results", "rp_suite", "06_data_for_pdf", "rp_catalog.json"), encoding="utf-8"))
    matches = [r for r in cat["records"] if r["plot_id"] == args.plot_id]
    if not matches:
        raise KeyError(f"Plot id not found: {args.plot_id}")
    export_record_to_pdf(matches[0], args.out_pdf)
    print(f"Exported PDF -> {args.out_pdf}")


if __name__ == "__main__":
    main()
