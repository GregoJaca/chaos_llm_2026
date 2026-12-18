"""Summarise the recurrence-plot catalog (RQA + cross-mode Jaccard).

Reads  results/looped/rp_suite/06_catalog/rp_catalog.csv
Writes results/looped/analysis/rp_catalog_summary.csv
       results/looped/analysis/rp_catalog_summary.md
       results/looped/figures/rp_*.png

Usage: python scripts/looped/rp_summary.py [--catalog ...] [--out-dir ...] [--fig-dir ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TAG_ORDER = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32",
             "sensenova_bf16", "inkling_bf16", "inkling_base_bf16"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B (FP32)",
    "ouro26_fp32": "Ouro-2.6B (FP32)",
    "huginn_fp32": "Huginn-0125 (FP32)",
    "sensenova_bf16": "SenseNova-Loop-9B (bf16)",
    "inkling_bf16": "Inkling-2-Mini (bf16)",
    "inkling_base_bf16": "Inkling-2-Mini-Base (bf16)",
}
COLORS = {
    "ouro14_fp32": "#1f77b4", "ouro26_fp32": "#2ca02c", "huginn_fp32": "#d62728",
    "sensenova_bf16": "#9467bd", "inkling_bf16": "#ff7f0e", "inkling_base_bf16": "#8c564b",
}
MODE_ORDER = ["ar", "tf", "loop", "replay", "crn"]
MODE_COLORS = {"ar": "#1f77b4", "tf": "#e6a100", "loop": "#2ca02c",
               "replay": "#d62728", "crn": "#9467bd"}


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def med(vals):
    a = [fnum(v) for v in vals]
    a = [v for v in a if v is not None]
    return float(np.median(a)) if a else float("nan")


def get(row, k):
    return fnum(row.get(k))


def read_catalog(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=os.path.join(REPO, "results", "looped", "rp_suite",
                                                      "06_catalog", "rp_catalog.csv"))
    ap.add_argument("--counts", default=None)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "looped", "analysis"))
    ap.add_argument("--fig-dir", default=os.path.join(REPO, "results", "looped", "figures"))
    args = ap.parse_args()
    if args.counts is None:
        args.counts = os.path.join(os.path.dirname(args.catalog), "counts.json")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    rows = read_catalog(args.catalog)
    print(f"catalog rows: {len(rows)}")
    counts = {}
    if os.path.exists(args.counts):
        counts = json.load(open(args.counts, encoding="utf-8"))

    # ---------- aggregate ----------
    read = defaultdict(list)
    by_pass = defaultdict(list)
    by_layer = defaultdict(list)
    by_pair = defaultdict(dict)
    n_runs = set()
    for r in rows:
        ph, tag, kind = r.get("phase", ""), r.get("tag", ""), r.get("kind", "")
        if not tag:
            continue
        rk = r.get("r", "")
        n_runs.add(r.get("run", ""))
        if kind == "read":
            read[(ph, tag, r.get("mode", ""), rk)].append(r)
        elif kind == "pass":
            by_pass[(ph, tag, r.get("mode", ""), int(fnum(r.get("pass_idx")) or 0), rk)].append(r)
        elif kind == "layer":
            by_layer[(ph, tag, r.get("mode", ""), rk)].append(r)
        elif kind == "mode_pair":
            by_pair[(ph, tag, r.get("R", ""), rk)][r.get("mode", "")] = r

    def phase_rows(store, ph, tag, mode):
        return [x for (p, t, m, _rk), rs in store.items()
                if p == ph and t == tag and m == mode for x in rs]

    # write flat summary CSV
    out_rows = []
    for (ph, tag, mode, rk), rs in sorted(read.items()):
        out_rows.append(dict(section="read", phase=ph, tag=tag, mode=mode, r=rk, key="", n=len(rs),
                             det_med=med([x.get("rqa_det") for x in rs]),
                             lam_med=med([x.get("rqa_lam") for x in rs]),
                             entr_med=med([x.get("rqa_entr") for x in rs]),
                             lmean_med=med([x.get("rqa_l_mean") for x in rs]),
                             lmax_med=med([x.get("rqa_l_max") for x in rs]),
                             tt_med=med([x.get("rqa_tt") for x in rs]),
                             loop_frac=med([x.get("loop_detected") for x in rs]),
                             med_first_flip=med([x.get("med_first_flip") for x in rs]),
                             jaccard_med="", crp_sync_med=""))
    for (ph, tag, mode, p, rk), rs in sorted(by_pass.items()):
        out_rows.append(dict(section="pass", phase=ph, tag=tag, mode=mode, r=rk, key=str(p), n=len(rs),
                             det_med=med([x.get("rqa_det") for x in rs]),
                             lam_med=med([x.get("rqa_lam") for x in rs]),
                             entr_med=med([x.get("rqa_entr") for x in rs]),
                             lmean_med=med([x.get("rqa_l_mean") for x in rs]),
                             lmax_med=med([x.get("rqa_l_max") for x in rs]),
                             tt_med=med([x.get("rqa_tt") for x in rs]),
                             loop_frac="", med_first_flip="", jaccard_med="", crp_sync_med=""))
    for (ph, tag, mode, rk), rs in sorted(by_layer.items()):
        # one row per probed layer
        for lname in sorted(set(str(x.get("layer", "")) for x in rs),
                            key=lambda s: fnum(s) if fnum(s) is not None else 1e9):
            rr = [x for x in rs if str(x.get("layer", "")) == lname]
            out_rows.append(dict(section="layer", phase=ph, tag=tag, mode=mode, r=rk, key=str(lname),
                                 n=len(rr), det_med=med([x.get("rqa_det") for x in rr]),
                                 lam_med=med([x.get("rqa_lam") for x in rr]),
                                 entr_med=med([x.get("rqa_entr") for x in rr]),
                                 lmean_med=med([x.get("rqa_l_mean") for x in rr]),
                                 lmax_med=med([x.get("rqa_l_max") for x in rr]),
                                 tt_med=med([x.get("rqa_tt") for x in rr]),
                                 loop_frac="", med_first_flip="",
                                 jaccard_med="", crp_sync_med=""))
    for (ph, tag, R, rk), d in sorted(by_pair.items()):
        for pair, x in sorted(d.items()):
            out_rows.append(dict(section="mode_pair", phase=ph, tag=tag, mode=pair, r=rk, key=str(R),
                                 n=1, det_med="", lam_med="", entr_med="", lmean_med="",
                                 lmax_med="", tt_med="", loop_frac="", med_first_flip="",
                                 jaccard_med=get(x, "jaccard"),
                                 crp_sync_med=get(x, "crp_sync")))
    keys = ["section", "phase", "tag", "mode", "r", "key", "n", "det_med", "lam_med", "entr_med",
            "lmean_med", "lmax_med", "tt_med", "loop_frac", "med_first_flip",
            "jaccard_med", "crp_sync_med"]
    with open(os.path.join(args.out_dir, "rp_catalog_summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    # ---------- figures ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 160, "font.size": 9.2,
        "axes.titlesize": 10, "axes.labelsize": 9.0, "legend.fontsize": 7.2,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Fig 1: readout RP DET and LAM by mode, main phase
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    x = np.arange(len(MODE_ORDER)); wd = 0.38
    for ax, tag in zip(axes.ravel(), TAG_ORDER):
        dets = [med([r.get("rqa_det") for r in phase_rows(read, "main", tag, m)]) for m in MODE_ORDER]
        lams = [med([r.get("rqa_lam") for r in phase_rows(read, "main", tag, m)]) for m in MODE_ORDER]
        ax.bar(x - wd / 2, dets, wd, color="#1f77b4", label="DET")
        ax.bar(x + wd / 2, lams, wd, color="#9ecae1", label="LAM")
        ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in MODE_ORDER])
        ax.set_ylim(0, 1.05); ax.set_ylabel("median RQA value")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, loc="upper right")
    fig.suptitle("Readout-state recurrence quantification by feedback mode (main runs, cosine RP, RR=0.03, Theiler=1)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "rp_read_det_lam_by_mode.png"))
    plt.close(fig)

    # Fig 2: cross-mode Jaccard heatmaps (main)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, tag in zip(axes.ravel(), TAG_ORDER):
        M = np.full((len(MODE_ORDER), len(MODE_ORDER)), np.nan)
        np.fill_diagonal(M, 1.0)
        have = False
        for (ph, tg, R, rk), d in by_pair.items():
            if ph != "main" or tg != tag:
                continue
            for pair, rr in d.items():
                parts = pair.split("_vs_")
                if len(parts) != 2:
                    continue
                a, b = parts
                if a in MODE_ORDER and b in MODE_ORDER:
                    j = get(rr, "jaccard")
                    if j is not None:
                        i1, i2 = MODE_ORDER.index(a), MODE_ORDER.index(b)
                        M[i1, i2] = M[i2, i1] = j
                        have = True
        im = ax.imshow(np.ma.masked_invalid(M), vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(MODE_ORDER))); ax.set_xticklabels([m.upper() for m in MODE_ORDER])
        ax.set_yticks(range(len(MODE_ORDER))); ax.set_yticklabels([m.upper() for m in MODE_ORDER])
        for i in range(len(MODE_ORDER)):
            for j in range(len(MODE_ORDER)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                            fontsize=6.7, color="white" if M[i, j] < 0.55 else "black")
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=7.0, color="#888888")
        ax.set_title(PRETTY[tag]); ax.grid(False)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02,
                 label="Jaccard overlap of readout recurrence matrices (RR=0.03)")
    fig.suptitle("Cross-mode similarity of reference-trajectory recurrence plots (main runs)", y=0.98)
    fig.savefig(os.path.join(args.fig_dir, "rp_mode_jaccard.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3: layer-resolved DET profiles, main, AR vs LOOP plus other modes faint
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAG_ORDER):
        for mode, lw, alpha in (("tf", 0.8, 0.5), ("replay", 0.8, 0.5), ("crn", 0.8, 0.5),
                                ("ar", 1.5, 1.0), ("loop", 1.7, 1.0)):
            rs = phase_rows(by_layer, "main", tag, mode)
            if not rs:
                continue
            lnames = sorted(set(str(r.get("layer", "")) for r in rs),
                            key=lambda s: fnum(s) if fnum(s) is not None else 1e9)
            vals = []
            for ln in lnames:
                rr = [r for r in rs if str(r.get("layer", "")) == ln]
                vals.append(med([r.get("rqa_det") for r in rr]))
            if mode in ("ar", "loop") or True:
                ax.plot(range(len(lnames)), vals, marker="o" if mode in ("ar", "loop") else None,
                        ms=3.5, lw=lw, alpha=alpha, color=MODE_COLORS[mode], label=mode.upper())
            ax.set_xticks(range(len(lnames)))
            ax.set_xticklabels(lnames, fontsize=6.0, rotation=60)
            ax.set_ylim(0, 1.05)
        ax.set_xlabel("probed layer (actual layer index)")
        ax.set_ylabel("median DET of layer RP")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.4, ncol=2)
    fig.suptitle("Layer-resolved determinism of hidden-state recurrence (main reference trajectory, RR=0.03)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "rp_layer_det_profiles.png"))
    plt.close(fig)

    # Fig 4: pass-resolved DET, main
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAG_ORDER):
        for mode in MODE_ORDER:
            ps = sorted(set(k[3] for k in by_pass if k[0] == "main" and k[1] == tag and k[2] == mode))
            if not ps:
                continue
            vals = []
            for p in ps:
                rr = [x for (ph, tg, m, pp, rk), xs in by_pass.items()
                      if ph == "main" and tg == tag and m == mode and pp == p for x in xs]
                vals.append(med([r.get("rqa_det") for r in rr]))
            ax.plot(ps, vals, marker="o", ms=3.8, lw=1.3, color=MODE_COLORS[mode], label=mode.upper())
        ax.set_xticks(sorted(set(k[3] for k in by_pass if k[0] == "main" and k[1] == tag)) or range(4))
        ax.set_xlabel("loop pass p within token")
        ax.set_ylabel("median DET of pass-state RP")
        ax.set_ylim(0, 1.05)
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.4, ncol=2)
    fig.suptitle("Pass-resolved determinism of reference hidden states within one token (main runs, RR=0.03)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "rp_pass_det_profiles.png"))
    plt.close(fig)

    # ---------- markdown summary ----------
    md = []
    md.append("# Recurrence-plot catalog summary\n")
    md.append(f"Catalog rows: {len(rows)}; catalog runs: {len(n_runs)}; PNG files: {sum(counts.values()) if counts else 'n/a'}.")
    md.append("All recurrence plots use cosine distance on hidden states, threshold = quantile giving RR=0.03, Theiler=1.")
    md.append("Values below are medians over runs/prompt (one prompt here).\n")

    md.append("## Main readout RP (h_ref_read, T=400)\n")
    md.append("| Model | mode | DET | LAM | ENTR | L mean | TT | frac loop-detected | med first flip |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for tag in TAG_ORDER:
        for mode in MODE_ORDER:
            rs = phase_rows(read, "main", tag, mode)
            if not rs:
                continue
            md.append(f"| {PRETTY[tag]} | {mode.upper()} | "
                      f"{med([r.get('rqa_det') for r in rs]):.2f} | "
                      f"{med([r.get('rqa_lam') for r in rs]):.2f} | "
                      f"{med([r.get('rqa_entr') for r in rs]):.2f} | "
                      f"{med([r.get('rqa_l_mean') for r in rs]):.1f} | "
                      f"{med([r.get('rqa_tt') for r in rs]):.1f} | "
                      f"{med([r.get('loop_detected') for r in rs]):.2f} | "
                      f"{med([r.get('med_first_flip') for r in rs]):.0f} |")
    md.append("")

    md.append("## Main cross-mode readout RP Jaccard\n")
    pairs = sorted(set(k for (ph, tag, R, rk), d in by_pair.items() if ph == "main" for k in d))
    md.append("| mode pair | " + " | ".join(PRETTY[t] for t in TAG_ORDER) + " | mean |")
    md.append("|---|" + "---|" * len(TAG_ORDER) + "---|")
    for pair in pairs:
        vals = []
        for tag in TAG_ORDER:
            rr = None
            for (ph, tg, R, rk), d in by_pair.items():
                if ph == "main" and tg == tag and pair in d:
                    rr = d[pair]
                    break
            vals.append(get(rr, "jaccard") if rr is not None else None)
        cells = [f"{v:.2f}" if v is not None else "-" for v in vals]
        vv = [v for v in vals if v is not None]
        md.append(f"| {pair.replace('_vs_', ' vs ').upper()} | " + " | ".join(cells) +
                  f" | {np.mean(vv):.2f} |" if vv else f"| {pair} | " + " | ".join(cells) + " | - |")
    md.append("")

    md.append("## RS-sweep cross-mode readout RP Jaccard (AR vs LOOP)\n")
    md.append("| Model | R | Jaccard | CRP diagonal sync |")
    md.append("|---|---|---|---|")
    for tag in TAG_ORDER:
        for key in sorted([k for k in by_pair if k[0] == "rsweep" and k[1] == tag],
                          key=lambda k: (fnum(k[2]) or 0)):
            d = by_pair[key]
            for pair, rr in sorted(d.items()):
                md.append(f"| {PRETTY[tag]} | {key[2]} | {get(rr, 'jaccard'):.2f} | "
                          f"{get(rr, 'crp_sync'):.2f} |")
    md.append("")

    md.append("## Pass-resolved DET (main, medians over runs)\n")
    md.append("| Model | mode | pass 0 | pass 1 | pass 2 | pass 3 |")
    md.append("|---|---|---|---|---|---|")
    for tag in TAG_ORDER:
        for mode in ("ar", "loop"):
            vals = []
            for p in range(4):
                rr = [x for (ph, tg, m, pp, rk), xs in by_pass.items()
                      if ph == "main" and tg == tag and m == mode and pp == p for x in xs]
                if not rr:
                    vals.append("-")
                else:
                    vals.append(f"{med([r.get('rqa_det') for r in rr]):.2f}")
            if any(v != "-" for v in vals):
                md.append(f"| {PRETTY[tag]} | {mode.upper()} | " + " | ".join(vals) + " |")
    md.append("")

    with open(os.path.join(args.out_dir, "rp_catalog_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("wrote", os.path.join(args.out_dir, "rp_catalog_summary.csv"))
    print("wrote", os.path.join(args.out_dir, "rp_catalog_summary.md"))
    print("figures written to", args.fig_dir)


if __name__ == "__main__":
    main()
