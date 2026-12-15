#!/usr/bin/env python3
"""Re-make seven selected recurrence-plot figures in the updated RP style.

Titles carry only the model and the generation mode (plus "loop replay" where
relevant).  The RP rendering follows the simplified paper style: square panel,
black-on-white, ticks only at the first and last step, no metrics or guide
lines.  Difference panels keep the established red/blue/black legend.

Run on x11 from anywhere:
    python3 make_figures.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = os.path.expanduser("~/LLM")
REPO = os.path.join(ROOT, "chaos_llm_2026")
sys.path.insert(0, os.path.join(REPO, "src"))
from chaos_llm.rp.metrics import (  # noqa: E402
    compare_rps,
    compute_rqa,
    detect_loop_onset,
    pairwise_distance,
    threshold_matrix,
)

EXTRACT = os.path.join(ROOT, "rp_extracted")
CACHE_DIR = os.path.join(ROOT, "rp_final", "06_data_for_pdf")
OUT = os.path.join(ROOT, "rp_remake_2026-12-15")
RR = 0.05
THEILER = 1
MAX_RENDER_DIM = 1000  # OR-pool larger RPs, as in the original suite
MIN_EMBED_PX = 800  # only pad tiny RPs; never upsample large ones (moiré)

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#111111",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

COL_A = "#d62728"  # first / loop / perturbed
COL_B = "#1f77b4"  # second / replay / reference
COL_SHARED = "#111827"
DIFF4_CMAP = ListedColormap(["#1f77b4", "#ffffff", "#111827", "#d62728"])  # B, none, shared, A


# --------------------------------------------------------------------------- #
# RP primitives (same parameters as the original suite: cosine, RR=0.05)
# --------------------------------------------------------------------------- #
def make_rp(X: np.ndarray):
    X = np.asarray(X, dtype=np.float32)
    D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    R, info = threshold_matrix(D, target_rr=RR, method="quantile", theiler=THEILER)
    return D, R, info


def downsample_binary_or(R: np.ndarray, max_dim: int = MAX_RENDER_DIM) -> np.ndarray:
    n, m = R.shape
    if n <= max_dim and m <= max_dim:
        return np.asarray(R, dtype=bool)
    step = int(np.ceil(max(n, m) / max_dim))
    h, w = (n // step) * step, (m // step) * step
    blk = np.asarray(R, dtype=bool)[:h, :w].reshape(n // step, step, m // step, step)
    return np.any(blk, axis=(1, 3))


def upsample_nearest(R: np.ndarray, min_px: int = MIN_EMBED_PX) -> np.ndarray:
    """Pad only genuinely small RPs.  Large ones stay native: upsampling a
    period-2 RP and letting the backend point-sample it back down produces a
    checkerboard moiré, which is worse than letting the raster be shown 1:1."""
    if min(R.shape) >= 400:
        return R
    k = int(np.ceil(min_px / min(R.shape)))
    return np.repeat(np.repeat(R, k, axis=0), k, axis=1)


def diff_code(R_a: np.ndarray, R_b: np.ndarray) -> np.ndarray:
    """0 = B only, 1 = neither, 2 = shared, 3 = A only (matches the old suite)."""
    Ra = downsample_binary_or(R_a)
    Rb = downsample_binary_or(R_b)
    n = min(Ra.shape[0], Rb.shape[0])
    m = min(Ra.shape[1], Rb.shape[1])
    Ra, Rb = Ra[:n, :m], Rb[:n, :m]
    code = np.ones((n, m), dtype=np.uint8)
    code[Rb & ~Ra] = 0
    code[Ra & Rb] = 2
    code[Ra & ~Rb] = 3
    return code


def style_axes(ax, n: int, m: int, title: str) -> None:
    ax.set_xlim(0.5, m + 0.5)
    ax.set_ylim(0.5, n + 0.5)
    ax.set_xticks([1, n])
    ax.set_yticks([1, m])
    ax.set_xticklabels(["1", str(n)])
    ax.set_yticklabels(["1", str(m)])
    ax.tick_params(labelsize=10.3, width=0.6, length=3.0, pad=2.5)
    ax.set_xlabel(r"Step $j$", fontsize=11.5, labelpad=3)
    ax.set_ylabel(r"Step $i$", fontsize=11.5, labelpad=3)
    ax.set_title(title, fontsize=12.2, pad=7)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def new_fig():
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.135, top=0.905)
    return fig, ax


def draw_single(ax, R: np.ndarray, title: str) -> None:
    n, m = R.shape
    disp = upsample_nearest(downsample_binary_or(R))
    ax.imshow(
        disp.astype(np.uint8),
        cmap="binary",
        vmin=0,
        vmax=1,
        origin="lower",
        aspect="equal",
        extent=(0.5, m + 0.5, 0.5, n + 0.5),
        interpolation="nearest",
        resample=False,
    )
    style_axes(ax, n, m, title)


def draw_diff(ax, R_a: np.ndarray, R_b: np.ndarray, title: str, label_a: str, label_b: str) -> None:
    n = min(R_a.shape[0], R_b.shape[0])
    m = min(R_a.shape[1], R_b.shape[1])
    code = upsample_nearest(diff_code(R_a, R_b))
    ax.imshow(
        code,
        cmap=DIFF4_CMAP,
        vmin=0,
        vmax=3,
        origin="lower",
        aspect="equal",
        extent=(0.5, m + 0.5, 0.5, n + 0.5),
        interpolation="nearest",
        resample=False,
    )
    style_axes(ax, n, m, title)
    handles = [
        Patch(facecolor=COL_A, edgecolor="none", label=label_a),
        Patch(facecolor=COL_B, edgecolor="none", label=label_b),
        Patch(facecolor=COL_SHARED, edgecolor="none", label="Shared"),
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        borderpad=0.25,
        handlelength=1.1,
        handleheight=1.0,
        handletextpad=0.5,
        labelspacing=0.22,
        borderaxespad=0.15,
    )
    leg.set_zorder(5)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_npz(path: str):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def meta_of(d) -> dict:
    raw = d.get("meta_json", "{}")
    if hasattr(raw, "item"):
        raw = raw.item()
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


def cache_check(plot_id: str, R: np.ndarray) -> float:
    """IoU against the packed cache of the original suite (sanity check)."""
    try:
        with open(os.path.join(CACHE_DIR, "rp_catalog.json"), encoding="utf-8") as f:
            cat = json.load(f)
        shape = cat["pack_shapes"][plot_id]
        with np.load(os.path.join(CACHE_DIR, "rp_packed_cache.npz")) as z:
            packed = z[plot_id]
        ref = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(bool)
        ours = downsample_binary_or(R, max_dim=max(shape))
        n = min(ref.shape[0], ours.shape[0])
        m = min(ref.shape[1], ours.shape[1])
        ref, ours = ref[:n, :m], ours[:n, :m]
        union = np.logical_or(ref, ours).sum()
        return float(np.logical_and(ref, ours).sum() / union) if union else 1.0
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"  [cache-check skipped for {plot_id}: {exc}]")
        return float("nan")


def row_of(d, layer: str, idx: int) -> np.ndarray:
    return np.asarray(d[f"h_{layer}"][idx], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Figure definitions
# --------------------------------------------------------------------------- #
FIGURES = []


def add_figure(fname, title, kind, R_a, R_b, label_a, label_b, manifest):
    FIGURES.append(
        dict(
            fname=fname,
            title=title,
            kind=kind,
            R_a=R_a,
            R_b=R_b,
            label_a=label_a,
            label_b=label_b,
            manifest=manifest,
        )
    )


def build_figures():
    # 1. Closed loop vs its matched loop replay (Pythia-410M, first layer, r=0.3)
    loop_path = os.path.join(EXTRACT, "paired_loop_replay/pythia410/cybersecurity__T0.5__loop.npz")
    rep_path = os.path.join(EXTRACT, "paired_loop_replay/pythia410/cybersecurity__T0.5__replay.npz")
    dl = load_npz(loop_path)
    dr = load_npz(rep_path)
    assert np.array_equal(dl["e_ref"], dr["e_ref"]), "replay is not matched to the loop orbit"
    radii = np.asarray(dl["radii"], dtype=float)
    idx = int(np.argmax(radii))  # r = 0.3
    D_l, R_l, info_l = make_rp(row_of(dl, "first", idx))
    D_r, R_r, info_r = make_rp(row_of(dr, "first", idx))
    cmp = compare_rps(D_l, D_r, target_rr=RR, theiler=THEILER)
    print(f"[1] loop vs loop replay: jaccard={cmp['jaccard']:.6f} det_loop={cmp['rqa_a']['det']:.6f} det_replay={cmp['rqa_b']['det']:.6f}")
    assert abs(cmp["rqa_a"]["det"] - 0.9946908437474475) < 1e-9, "loop RP does not match the old figure"
    assert abs(cmp["jaccard"] - 0.08) < 0.005, "jaccard does not match the old figure"
    add_figure(
        "01_pythia410_loop_vs_loop_replay_first.pdf",
        "Pythia-410M | loop vs loop replay",
        "diff",
        R_l,
        R_r,
        "Loop only",
        "Loop replay only",
        dict(
            model="Pythia-410M",
            mode="loop vs loop replay",
            layer="first",
            comparison="closed soft loop vs matched teacher-forced replay of the same loop orbit",
            prompt="cybersecurity",
            temperature="0.5",
            radius=f"{radii[idx]:.3g}",
            n=int(D_l.shape[0]),
            eps=f"{info_l['eps']:.6g}",
            rr=RR,
            det=f"{cmp['rqa_a']['det']:.6f}",
            lam=f"{cmp['rqa_a']['lam']:.6f}",
            tt=f"{cmp['rqa_a']['tt']:.6f}",
            jaccard=f"{cmp['jaccard']:.6f}",
            dist_corr=f"{cmp['dist_corr']:.6f}",
            source="rp_extracted/paired_loop_replay/pythia410/cybersecurity__T0.5__{loop,replay}.npz",
            cache_iou="n/a (difference RP)",
        ),
    )

    # 2. First vs last layer of the same loop trajectory (Pythia-410M)
    p = os.path.join(EXTRACT, "softloop_existing/pythia410/longloop__pythia__T1.0__loop.npz")
    d = load_npz(p)
    D_last, R_last, info_last = make_rp(d["h_last"])
    D_first, R_first, info_first = make_rp(d["h_first"])
    cmp = compare_rps(D_last, D_first, target_rr=RR, theiler=THEILER)
    print(f"[2] first vs last: jaccard={cmp['jaccard']:.6f} det_last={cmp['rqa_a']['det']:.6f} det_first={cmp['rqa_b']['det']:.6f}")
    assert abs(cmp["rqa_a"]["det"] - 0.8657728864432216) < 1e-9, "last-layer RP does not match the old figure"
    add_figure(
        "02_pythia410_loop_first_vs_last.pdf",
        "Pythia-410M | loop",
        "diff",
        R_last,
        R_first,
        "Last layer only",
        "First layer only",
        dict(
            model="Pythia-410M",
            mode="loop",
            layer="first vs last",
            comparison="last layer vs first layer of the same trajectory",
            prompt="longloop",
            temperature="1.0",
            radius="-",
            n=int(D_last.shape[0]),
            eps=f"{info_last['eps']:.6g}",
            rr=RR,
            det=f"{cmp['rqa_a']['det']:.6f}",
            lam=f"{cmp['rqa_a']['lam']:.6f}",
            tt=f"{cmp['rqa_a']['tt']:.6f}",
            jaccard=f"{cmp['jaccard']:.6f}",
            dist_corr=f"{cmp['dist_corr']:.6f}",
            source="rp_extracted/softloop_existing/pythia410/longloop__pythia__T1.0__loop.npz",
            cache_iou="n/a (difference RP)",
        ),
    )

    # 3. Single closed-loop RP (Qwen2.5-3B, first layer, T=1.4)
    p = os.path.join(EXTRACT, "softloop_existing/qwen25/softloop__qwen25_3b__T1.4.npz")
    d = load_npz(p)
    _, R, info = make_rp(d["h_first"])
    rqa = compute_rqa(R, theiler=THEILER, symmetric=True)
    iou = cache_check("first__loop__qwen25__softloop__qwen25_3b__T1.4", R)
    print(f"[3] qwen25 loop: det={rqa['det']:.6f} lam={rqa['lam']:.6f} cache IoU={iou:.4f}")
    assert abs(rqa["det"] - 0.9765190296016025) < 1e-9
    add_figure(
        "03_qwen25_loop_first.pdf",
        "Qwen2.5-3B | loop",
        "single",
        R,
        None,
        None,
        None,
        dict(
            model="Qwen2.5-3B",
            mode="loop",
            layer="first",
            comparison="single closed soft-loop recurrence plot",
            prompt="softloop",
            temperature="1.4",
            radius="-",
            n=int(R.shape[0]),
            eps=f"{info['eps']:.6g}",
            rr=RR,
            det=f"{rqa['det']:.6f}",
            lam=f"{rqa['lam']:.6f}",
            tt=f"{rqa['tt']:.6f}",
            jaccard="-",
            dist_corr="-",
            source="rp_extracted/softloop_existing/qwen25/softloop__qwen25_3b__T1.4.npz",
            cache_iou=f"{iou:.4f}",
        ),
    )

    # 4. Truncated pre-loop AR trajectory (Mamba-130M, first layer)
    p = os.path.join(EXTRACT, "paired_ar/mamba130/cybersecurity.npz")
    d = load_npz(p)
    D_full, _, _ = make_rp(row_of(d, "first", 0))
    fids = d.get("fed_ids")
    loop_info = detect_loop_onset(D=D_full, token_ids=(fids[0] if fids is not None else None))
    onset = int(loop_info["onset_idx"])
    assert onset == 89, f"unexpected pre-loop cut {onset}"
    D_cut = D_full[:onset, :onset]
    R_cut, info_cut = threshold_matrix(D_cut, target_rr=RR, method="quantile", theiler=THEILER)
    rqa = compute_rqa(R_cut, theiler=THEILER, symmetric=True)
    iou = cache_check("trunc__first__free_run_ar__mamba130__free_run_ar__cybersecurity__ref", R_cut)
    print(f"[4] mamba AR pre-loop cut: N={onset} det={rqa['det']:.6f} cache IoU={iou:.4f}")
    assert abs(rqa["det"] - 0.9285714285714286) < 1e-9
    add_figure(
        "04_mamba130_ar_preloop_first.pdf",
        "Mamba-130M | AR",
        "single",
        R_cut,
        None,
        None,
        None,
        dict(
            model="Mamba-130M",
            mode="AR",
            layer="first",
            comparison="autoregressive trajectory truncated at the detected loop onset",
            prompt="cybersecurity",
            temperature="greedy",
            radius="-",
            n=onset,
            eps=f"{info_cut['eps']:.6g}",
            rr=RR,
            det=f"{rqa['det']:.6f}",
            lam=f"{rqa['lam']:.6f}",
            tt=f"{rqa['tt']:.6f}",
            jaccard="-",
            dist_corr="-",
            source="rp_extracted/paired_ar/mamba130/cybersecurity.npz (row 0, pre-loop 0:89)",
            cache_iou=f"{iou:.4f}",
        ),
    )

    # 5. Perturbed vs unperturbed closed loop (Pythia-410M, first layer, T=0.5, r=0.3)
    dl = load_npz(os.path.join(EXTRACT, "paired_loop_replay/pythia410/cybersecurity__T0.5__loop.npz"))
    radii = np.asarray(dl["radii"], dtype=float)
    idx = int(np.argmax(radii))
    D_pert, R_pert, info_pert = make_rp(row_of(dl, "first", idx))
    D_ref, R_ref, _ = make_rp(row_of(dl, "first", 0))
    cmp = compare_rps(D_pert, D_ref, target_rr=RR, theiler=THEILER)
    print(f"[5] pythia loop pert vs ref: jaccard={cmp['jaccard']:.6f} dist_corr={cmp['dist_corr']:.6f}")
    assert abs(cmp["rqa_a"]["det"] - 0.9946908437474475) < 1e-9
    add_figure(
        "05_pythia410_loop_pert_vs_ref_first.pdf",
        "Pythia-410M | loop",
        "diff",
        R_pert,
        R_ref,
        "Perturbed loop only",
        "Unperturbed loop only",
        dict(
            model="Pythia-410M",
            mode="loop",
            layer="first",
            comparison="perturbed soft loop vs unperturbed reference",
            prompt="cybersecurity",
            temperature="0.5",
            radius=f"{radii[idx]:.3g}",
            n=int(D_pert.shape[0]),
            eps=f"{info_pert['eps']:.6g}",
            rr=RR,
            det=f"{cmp['rqa_a']['det']:.6f}",
            lam=f"{cmp['rqa_a']['lam']:.6f}",
            tt=f"{cmp['rqa_a']['tt']:.6f}",
            jaccard=f"{cmp['jaccard']:.6f}",
            dist_corr=f"{cmp['dist_corr']:.6f}",
            source="rp_extracted/paired_loop_replay/pythia410/cybersecurity__T0.5__loop.npz (rows 2 vs 0)",
            cache_iou="n/a (difference RP)",
        ),
    )

    # 6. Perturbed vs unperturbed AR (Pythia-410M step 0, last layer, r=0.25)
    p = os.path.join(EXTRACT, "paired_ar/pythia410_step0/cybersecurity.npz")
    d = load_npz(p)
    radii = np.asarray(d["radii"], dtype=float)
    idx = int(np.argmax(radii))
    D_pert, R_pert, info_pert = make_rp(row_of(d, "last", idx))
    D_ref, R_ref, _ = make_rp(row_of(d, "last", 0))
    cmp = compare_rps(D_pert, D_ref, target_rr=RR, theiler=THEILER)
    print(f"[6] pythia step0 AR pert vs ref: jaccard={cmp['jaccard']:.6f} dist_corr={cmp['dist_corr']:.6f}")
    assert abs(cmp["rqa_a"]["det"] - 0.5300079098279612) < 1e-9
    add_figure(
        "06_pythia410_step0_ar_pert_vs_ref_last.pdf",
        "Pythia-410M (step 0) | AR",
        "diff",
        R_pert,
        R_ref,
        "Perturbed only",
        "Unperturbed only",
        dict(
            model="Pythia-410M (step 0)",
            mode="AR",
            layer="last",
            comparison="perturbed autoregressive trajectory vs unperturbed reference",
            prompt="cybersecurity",
            temperature="greedy",
            radius=f"{radii[idx]:.3g}",
            n=int(D_pert.shape[0]),
            eps=f"{info_pert['eps']:.6g}",
            rr=RR,
            det=f"{cmp['rqa_a']['det']:.6f}",
            lam=f"{cmp['rqa_a']['lam']:.6f}",
            tt=f"{cmp['rqa_a']['tt']:.6f}",
            jaccard=f"{cmp['jaccard']:.6f}",
            dist_corr=f"{cmp['dist_corr']:.6f}",
            source="rp_extracted/paired_ar/pythia410_step0/cybersecurity.npz (rows 2 vs 0)",
            cache_iou="n/a (difference RP)",
        ),
    )

    # 7. Perturbed vs unperturbed closed loop (Mamba-130M, last layer, T=1.0, r=0.3)
    p = os.path.join(EXTRACT, "paired_loop_replay/mamba130/interstellar__T1.0__loop.npz")
    d = load_npz(p)
    radii = np.asarray(d["radii"], dtype=float)
    idx = int(np.argmax(radii))
    D_pert, R_pert, info_pert = make_rp(row_of(d, "last", idx))
    D_ref, R_ref, _ = make_rp(row_of(d, "last", 0))
    cmp = compare_rps(D_pert, D_ref, target_rr=RR, theiler=THEILER)
    print(f"[7] mamba loop pert vs ref: jaccard={cmp['jaccard']:.6f} dist_corr={cmp['dist_corr']:.6f}")
    assert abs(cmp["rqa_a"]["det"] - 0.721981525382163) < 1e-9
    add_figure(
        "07_mamba130_loop_pert_vs_ref_last.pdf",
        "Mamba-130M | loop",
        "diff",
        R_pert,
        R_ref,
        "Perturbed loop only",
        "Unperturbed loop only",
        dict(
            model="Mamba-130M",
            mode="loop",
            layer="last",
            comparison="perturbed soft loop vs unperturbed reference",
            prompt="interstellar",
            temperature="1.0",
            radius=f"{radii[idx]:.3g}",
            n=int(D_pert.shape[0]),
            eps=f"{info_pert['eps']:.6g}",
            rr=RR,
            det=f"{cmp['rqa_a']['det']:.6f}",
            lam=f"{cmp['rqa_a']['lam']:.6f}",
            tt=f"{cmp['rqa_a']['tt']:.6f}",
            jaccard=f"{cmp['jaccard']:.6f}",
            dist_corr=f"{cmp['dist_corr']:.6f}",
            source="rp_extracted/paired_loop_replay/mamba130/interstellar__T1.0__loop.npz (rows 2 vs 0)",
            cache_iou="n/a (difference RP)",
        ),
    )


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUT, exist_ok=True)
    build_figures()

    # per-figure PDFs and PNG previews
    png_paths = []
    combined_path = os.path.join(OUT, "00_all_figures.pdf")
    with PdfPages(combined_path) as pdf:
        for i, spec in enumerate(FIGURES, 1):
            fig, ax = new_fig()
            if spec["kind"] == "single":
                draw_single(ax, spec["R_a"], spec["title"])
            else:
                draw_diff(ax, spec["R_a"], spec["R_b"], spec["title"], spec["label_a"], spec["label_b"])
            pdf_path = os.path.join(OUT, spec["fname"])
            # dpi here controls the raster resolution embedded in the PDF;
            # the default (figure dpi = 100) gives only ~277 px for the RP.
            fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.03, dpi=600)
            png_path = os.path.join(OUT, spec["fname"].replace(".pdf", ".png"))
            fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.03, dpi=600)
            plt.close(fig)
            png_paths.append(png_path)
            print(f"  wrote {os.path.basename(pdf_path)}")

    # contact sheet
    cols, rows = 4, 2
    fig, axes = plt.subplots(rows, cols, figsize=(12.4, 6.6))
    for ax, p in zip(axes.ravel(), png_paths):
        ax.imshow(plt.imread(p))
        ax.axis("off")
    for ax in axes.ravel()[len(png_paths):]:
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.06, hspace=0.06)
    fig.savefig(os.path.join(OUT, "00_contact_sheet.png"), dpi=220, facecolor="white")
    plt.close(fig)

    # manifest
    fields = [
        "file", "title", "model", "mode", "layer", "comparison", "prompt", "temperature",
        "radius", "n", "rr", "eps", "det", "lam", "tt", "jaccard", "dist_corr", "source", "cache_iou",
    ]
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for spec in FIGURES:
            row = dict(spec["manifest"])
            row["file"] = spec["fname"].replace(".pdf", ".png")
            row["title"] = spec["title"]
            w.writerow(row)

    print(f"\nDone: {OUT}")
    print(f"  {len(FIGURES)} PDFs + PNGs, combined PDF, contact sheet, manifest.csv")


if __name__ == "__main__":
    main()
