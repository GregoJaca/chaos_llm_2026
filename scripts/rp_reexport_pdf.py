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


def export_record_to_pdf(rec: dict, out_pdf: str, cat_meta: dict) -> None:
    data_dir = os.path.join(REPO_ROOT, "results", "rp_suite", "06_data_for_pdf")
    pid = rec["plot_id"]
    R = None

    # 1. Try raw local source first for native resolution
    src = os.path.join(REPO_ROOT, rec.get("source_file", ""))
    if rec.get("source_file") and os.path.exists(src):
        if src.endswith(".npy"):
            D = np.load(src).astype(np.float32)
        else:
            d = np.load(src, allow_pickle=True)
            layer_k = "h_first" if rec["layer"] == "first" else "h_last"
            if layer_k in d:
                X = d[layer_k]
                if X.ndim == 3:
                    X = X[0]
                N = int(rec["N"])
                D = pairwise_distance(X[:N], metric=rec.get("metric", "cosine"))
                R, _ = threshold_matrix(D, target_rr=float(rec["target_rr"]), method="quantile", theiler=1)
        if R is None and src.endswith(".npy"):
            R, _ = threshold_matrix(D, target_rr=float(rec["target_rr"]), method="quantile", theiler=1)

    # 2. Fallback to bit-packed binary cache in 06_data_for_pdf/
    if R is None:
        shapes = cat_meta.get("pack_shapes", {})
        for cname in ("rp_packed_cache_x11.npz", "rp_packed_cache.npz"):
            cpath = os.path.join(data_dir, cname)
            if os.path.exists(cpath):
                with np.load(cpath) as z:
                    if pid in z and pid in shapes:
                        h, w = shapes[pid]
                        R = np.unpackbits(z[pid])[: h * w].reshape(h, w).astype(bool)
                        break

    if R is None:
        raise FileNotFoundError(f"Neither raw source nor packed cache found for {pid}")

    fig = Figure(figsize=(5.5, 5.5), facecolor="white")
    FigureCanvasPdf(fig)
    ax = fig.add_subplot(111)
    n, m = R.shape
    ax.imshow(R, cmap="binary", vmin=0, vmax=1, origin="lower", aspect="equal", extent=[0, m, 0, n], interpolation="nearest")
    ax.set_xlabel("Token / Step j", fontsize=11)
    ax.set_ylabel("Token / Step i", fontsize=11)
    ax.set_title(f"{rec['model']} | {rec['mode']} | {rec['prompt']} | {rec['layer']}\nRR={float(rec['rr']):.3f} DET={float(rec['det']):.2f} LAM={float(rec['lam']):.2f}", fontsize=9.5)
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
    export_record_to_pdf(matches[0], args.out_pdf, cat)
    print(f"Exported PDF -> {args.out_pdf}")


if __name__ == "__main__":
    main()
