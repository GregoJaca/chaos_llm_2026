"""Recurrence and phase-portrait figures for selected expanded runs."""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from chaos_llm.rp.metrics import pairwise_distance, threshold_matrix  # noqa: E402


def load(path):
    return np.load(path, allow_pickle=True)["h_ref_read"].astype(np.float32)


def rp(h):
    D = pairwise_distance(h, metric="cosine")
    R, _ = threshold_matrix(D, target_rr=.03, method="quantile", theiler=1)
    return R


def pca2(h):
    x = h - h.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 160, "font.size": 9,
                         "axes.titlesize": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def save(fig, path, plt):
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def read_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(REPO / "results" / "looped_expanded"))
    ap.add_argument("--summary", default=None)
    ap.add_argument("--fig-dir", default=str(REPO / "results" / "looped_expanded" / "figures"))
    args = ap.parse_args()
    if args.summary is None:
        args.summary = os.path.join(args.runs_root, "analysis", "expanded_summary.csv")
    os.makedirs(args.fig_dir, exist_ok=True)
    rows = read_rows(args.summary)
    plt = setup()

    # Ouro LOOP R-gallery at the most intermediate R=4 radius.
    tags = ["ouro14_fp32", "ouro26_fp32"]
    selected = {}
    for tag in tags:
        cand = [r for r in rows if r["phase"] == "rR" and r["tag"] == tag and r["mode"] == "loop" and r["R"] == "4"]
        if cand:
            selected[tag] = float(min(cand, key=lambda r: abs(float(r["win_frac"]) - .5))["r"])
    if len(selected) == 2:
        Rs = [1, 2, 4, 8]
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
        for i, tag in enumerate(tags):
            r = selected[tag]
            for j, R in enumerate(Rs):
                ax = axes[i, j]
                p = os.path.join(args.runs_root, tag, "p0", "rR", f"r{r:g}", f"R{R}", "loop", "softloop.npz")
                if not os.path.exists(p):
                    ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
                Rm = rp(load(p))
                ax.imshow(Rm, cmap="binary", interpolation="nearest")
                ax.set_title(f"R={R}"); ax.set_xticks([]); ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"{tag}\nr={r:g}")
        fig.suptitle("LOOP readout recurrence plots across loop count at an intermediate radius", y=.995)
        save(fig, os.path.join(args.fig_dir, "exp_rp_ouro_loop_R.png"), plt)

        fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
        for i, tag in enumerate(tags):
            r = selected[tag]
            for j, R in enumerate(Rs):
                ax = axes[i, j]
                for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
                    p = os.path.join(args.runs_root, tag, "p0", "rR", f"r{r:g}", f"R{R}", mode, "softloop.npz")
                    if not os.path.exists(p):
                        continue
                    z = pca2(load(p))
                    ax.plot(z[:, 0], z[:, 1], color=color, lw=.8, alpha=.8, label=mode.upper())
                    ax.scatter(z[0, 0], z[0, 1], color=color, s=18)
                    ax.scatter(z[-1, 0], z[-1, 1], color=color, s=22, marker="x")
                ax.set_title(f"R={R}"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
                if i == 0 and j == 0:
                    ax.legend(frameon=False, fontsize=7)
        fig.suptitle("Reference readout phase portraits — AR versus LOOP", y=.995)
        save(fig, os.path.join(args.fig_dir, "exp_pca_ouro_ar_loop.png"), plt)

    # Huginn LOOP R-gallery at the most intermediate R=4 radius.
    tag = "huginn_fp32"
    cand = [r for r in rows if r["phase"] == "rR" and r["tag"] == tag and r["mode"] == "loop" and r["R"] == "4"]
    if cand:
        r = float(min(cand, key=lambda x: abs(float(x["win_frac"]) - .5))["r"])
        Rs = [2, 4, 8, 16]
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
        for ax, R in zip(axes, Rs):
            p = os.path.join(args.runs_root, tag, "p0", "rR", f"r{r:g}", f"R{R}", "loop", "softloop.npz")
            if not os.path.exists(p):
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            ax.imshow(rp(load(p)), cmap="binary", interpolation="nearest")
            ax.set_title(f"R={R}"); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"Huginn LOOP readout recurrence across loop count (r={r:g})", y=.995)
        save(fig, os.path.join(args.fig_dir, "exp_rp_huginn_loop_R.png"), plt)

        fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
        for ax, R in zip(axes, Rs):
            for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
                p = os.path.join(args.runs_root, tag, "p0", "rR", f"r{r:g}", f"R{R}", mode, "softloop.npz")
                if not os.path.exists(p):
                    continue
                z = pca2(load(p))
                ax.plot(z[:, 0], z[:, 1], color=color, lw=.8, alpha=.8, label=mode.upper())
                ax.scatter(z[0, 0], z[0, 1], color=color, s=18)
                ax.scatter(z[-1, 0], z[-1, 1], color=color, s=22, marker="x")
            ax.set_title(f"R={R}"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            if R == Rs[0]:
                ax.legend(frameon=False, fontsize=7)
        fig.suptitle(f"Huginn reference phase portraits — AR versus LOOP (r={r:g})", y=.995)
        save(fig, os.path.join(args.fig_dir, "exp_pca_huginn_ar_loop.png"), plt)

    # Inkling trained/Base at r=0,30,100, R=3, prompt 0, LOOP.
    match_tags = ["inkling_bf16", "inkling_base_bf16"]
    radii = [0.0, 30.0, 100.0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for i, tag in enumerate(match_tags):
        for j, r in enumerate(radii):
            ax = axes[i, j]
            p = os.path.join(args.runs_root, tag, "p0", "match", f"r{r:g}", "R3", "p0", "loop", "softloop.npz")
            if not os.path.exists(p):
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            ax.imshow(rp(load(p)), cmap="binary", interpolation="nearest")
            ax.set_title(f"r={r:g}, R=3"); ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(tag)
    fig.suptitle("Matched Inkling trained/Base LOOP readout recurrence plots", y=.995)
    save(fig, os.path.join(args.fig_dir, "exp_rp_inkling_trained_base.png"), plt)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for i, tag in enumerate(match_tags):
        for j, r in enumerate(radii):
            ax = axes[i, j]
            p = os.path.join(args.runs_root, tag, "p0", "match", f"r{r:g}", "R3", "p0", "loop", "softloop.npz")
            if not os.path.exists(p):
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            z = pca2(load(p))
            sc = ax.scatter(z[:, 0], z[:, 1], c=np.arange(len(z)), s=8, cmap="viridis", alpha=.8)
            ax.plot(z[:, 0], z[:, 1], color="k", lw=.4, alpha=.35)
            ax.scatter(z[0, 0], z[0, 1], color="red", s=22, label="start")
            ax.scatter(z[-1, 0], z[-1, 1], color="black", s=24, marker="x", label="end")
            ax.set_title(f"r={r:g}, R=3"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            if i == 0 and j == 0:
                fig.colorbar(sc, ax=ax, fraction=.046, pad=.02, label="token step")
                ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Matched Inkling trained/Base reference phase portraits (color = time)", y=.995)
    save(fig, os.path.join(args.fig_dir, "exp_pca_inkling_trained_base.png"), plt)
    print("wrote recurrence and phase-portrait figures to", args.fig_dir)


if __name__ == "__main__":
    main()
