"""Methodological validation & Reviewer R1.3 sensitivity study for Recurrence Plots.

Evaluates cleanly in parallel across CPU workers:
  1) RR sweep [0.005 .. 0.20] on real LLM trajectories vs Phase/Shuffle/Block surrogates
  2) Why fixed absolute threshold eps fails across dimensions, layers, and temperatures
  3) Cosine vs Euclidean metric consistency & LayerNorm radial sensitivity
  4) Theiler window W in {1, 2, 5, 10, 20} and Global Quantile vs FAN robustness
  5) Layer 0 (raw token embedding duplicates) vs Layer 1 (first block) vs Layer Last
"""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import csv
import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.stats import spearmanr

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chaos_llm.rp.metrics import (
    compute_rqa,
    detect_loop_onset,
    make_surrogate,
    pairwise_distance,
    threshold_matrix,
)

RR_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]


def _roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (pos.size * neg.size))


def _gather_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    # 1. Multi-layer dim/acts.npz (all 4 trained models x 3 prompts, N=400, layers 0, 1, last)
    for mdir in sorted(glob.glob(os.path.join(REPO_ROOT, "results", "local_data", "dim", "*"))):
        af = os.path.join(mdir, "acts.npz")
        if not os.path.exists(af):
            continue
        mname = os.path.basename(mdir)
        d = np.load(af, allow_pickle=True)
        acts = d["acts"]
        L_last = acts.shape[1] - 1
        for pi in range(acts.shape[0]):
            for lname, li in [("layer0", 0), ("first", 1), ("last", L_last)]:
                jobs.append({
                    "id": f"dim_{mname}_p{pi}_{lname}",
                    "model": mname,
                    "group": f"AR_dim_{lname}",
                    "layer": lname,
                    "mode": "ar_greedy",
                    "T": "greedy",
                    "X": acts[pi, li].astype(np.float32),
                })

    # 2. Long AR last-layer (DeepSeek N=1000, 6 diverse prompts)
    long_last_dir = os.path.join(REPO_ROOT, "results", "local_data", "long_last")
    for fname in ["interstellar_travel.npz", "childhood_experiences.npz", "evolution_of_language.npz", "history_of_computing.npz", "cybersecurity.npz", "healthy_habits.npz"]:
        fpath = os.path.join(long_last_dir, fname)
        if not os.path.exists(fpath):
            continue
        d = np.load(fpath)
        gids = d["gen_ids"]
        loop_info = detect_loop_onset(token_ids=gids)
        jobs.append({
            "id": f"long_{os.path.splitext(fname)[0]}",
            "model": "ds15",
            "group": "AR_long_loop" if loop_info["has_loop"] else "AR_long_nonloop",
            "layer": "last",
            "mode": "ar_greedy",
            "T": "greedy",
            "X": d["h_last"][:800].astype(np.float32),
        })

    # 3. Softloop states (ds15 across T, qwen25_3b, randqwen control; S=800 prefix for crisp stats & fast surrogates)
    for mname, subdir in [("ds15", "ds15"), ("qwen25_3b", "qwen25_3b"), ("randqwen", "randqwen")]:
        for tdir in sorted(glob.glob(os.path.join(REPO_ROOT, "results", "softloop_states", subdir, "T*"))):
            sf = os.path.join(tdir, "softloop.npz")
            if not os.path.exists(sf):
                continue
            d = np.load(sf)
            Tlabel = os.path.basename(tdir)
            jobs.append({
                "id": f"soft_{mname}_{Tlabel}",
                "model": mname,
                "group": "control_randqwen" if mname == "randqwen" else f"softloop_{Tlabel}",
                "layer": "last",
                "mode": "softloop",
                "T": Tlabel,
                "X": d["h_ref"][:800].astype(np.float32),
            })
    return jobs


def _process_one_job(it: Dict[str, Any]) -> Dict[str, Any]:
    tid = it["id"]
    X = it["X"]
    D_cos = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    vals_off = D_cos[np.triu_indices(X.shape[0], k=1)]

    fixed_row = {
        "id": tid,
        "model": it["model"],
        "layer": it["layer"],
        "mode": it["mode"],
        "T": it.get("T", "greedy"),
        "D_dim": int(X.shape[1]),
        "N": int(X.shape[0]),
        "q01": float(np.quantile(vals_off, 0.01)),
        "q03": float(np.quantile(vals_off, 0.03)),
        "q05": float(np.quantile(vals_off, 0.05)),
        "q10": float(np.quantile(vals_off, 0.10)),
        "median": float(np.median(vals_off)),
        "std": float(np.std(vals_off)),
        "rr_at_fixed_0.30": float(np.mean(vals_off <= 0.30)),
        "frac_exact_zero": float(np.mean(vals_off <= 1e-6)),
    }

    rows: List[Dict[str, Any]] = []
    cos_euc_rows: List[Dict[str, Any]] = []
    theiler_fan_rows: List[Dict[str, Any]] = []

    if it["layer"] == "layer0":
        for rr in [0.03, 0.05]:
            R, info = threshold_matrix(D_cos, target_rr=rr, method="quantile", theiler=1)
            m = compute_rqa(R, theiler=1, symmetric=True)
            rows.append({"id": tid, "model": it["model"], "group": it["group"], "layer": it["layer"], "mode": it["mode"], "kind": "real", "rr_target": rr, "eps": info["eps"], **m})
        return {"fixed": fixed_row, "rows": rows, "cos_euc": cos_euc_rows, "theiler": theiler_fan_rows, "keep_D": (D_cos if tid == "dim_phi4mini_p0_layer0" else None)}

    D_phase = pairwise_distance(make_surrogate(X, kind="phase", seed=11), metric="cosine", compute_dtype=np.float32)
    D_shuf = pairwise_distance(make_surrogate(X, kind="shuffle", seed=22), metric="cosine", compute_dtype=np.float32)
    D_block = pairwise_distance(make_surrogate(X, kind="block", seed=33, block_size=8), metric="cosine", compute_dtype=np.float32)

    for rr in RR_GRID:
        for kname, Dm in [("real", D_cos), ("phase_surr", D_phase), ("shuffle_surr", D_shuf), ("block_surr", D_block)]:
            R, info = threshold_matrix(Dm, target_rr=rr, method="quantile", theiler=1)
            m = compute_rqa(R, theiler=1, symmetric=True)
            rows.append({"id": tid, "model": it["model"], "group": it["group"], "layer": it["layer"], "mode": it["mode"], "kind": kname, "rr_target": rr, "eps": info["eps"], **m})

    if tid.startswith("dim_") or tid.startswith("long_") or tid in ("soft_ds15_T0.5", "soft_ds15_T1.0", "soft_randqwen_T1.0"):
        D_euc = pairwise_distance(X, metric="euclidean", compute_dtype=np.float32)
        valid = np.triu(np.ones_like(D_cos, dtype=bool), k=1)
        for rr in (0.03, 0.05, 0.08):
            Rc, _ = threshold_matrix(D_cos, target_rr=rr, method="quantile", theiler=1)
            Re, _ = threshold_matrix(D_euc, target_rr=rr, method="quantile", theiler=1)
            mc = compute_rqa(Rc, theiler=1, symmetric=True)
            me = compute_rqa(Re, theiler=1, symmetric=True)
            inter = np.sum(Rc & Re & valid)
            union = np.sum((Rc | Re) & valid)
            cos_euc_rows.append({
                "id": tid, "model": it["model"], "layer": it["layer"], "rr_target": rr,
                "cos_det": mc["det"], "euc_det": me["det"], "cos_lam": mc["lam"], "euc_lam": me["lam"],
                "cos_tt": mc["tt"], "euc_tt": me["tt"],
                "jaccard_cos_euc": float(inter / union) if union else 1.0,
            })

    if tid.startswith("dim_") or tid.startswith("long_"):
        for w in (1, 2, 5, 10, 20):
            Rw, _ = threshold_matrix(D_cos, target_rr=0.05, method="quantile", theiler=w)
            mw = compute_rqa(Rw, theiler=w, symmetric=True)
            theiler_fan_rows.append({"id": tid, "model": it["model"], "layer": it["layer"], "method": f"quantile_w{w}", "w": w, **mw})
        Rfan, _ = threshold_matrix(D_cos, target_rr=0.05, method="fan", theiler=1)
        mfan = compute_rqa(Rfan, theiler=1, symmetric=False)
        theiler_fan_rows.append({"id": tid, "model": it["model"], "layer": it["layer"], "method": "fan_w1", "w": 1, **mfan})

    keep = D_cos if tid in ("long_interstellar_travel", "soft_ds15_T1.0", "dim_phi4mini_p0_first", "dim_phi4mini_p0_last") else None
    return {"fixed": fixed_row, "rows": rows, "cos_euc": cos_euc_rows, "theiler": theiler_fan_rows, "keep_D": keep}


def _make_figures(out_dir: str, summary: Dict[str, Any], dist_cache: Dict[str, np.ndarray]) -> None:
    rrs = np.asarray(summary["rr_grid"])
    sw = summary["sweep_summary"]
    keys = [f"{r:.3f}" for r in rrs]

    fig = Figure(figsize=(11.5, 8.6), dpi=200, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    ax = axes[0, 0]
    ax.plot(rrs, [sw[k]["det_real_mean"] for k in keys], "o-", lw=2, color="#111827", label="Trained LLMs (Real)")
    ax.plot(rrs, [sw[k]["det_block_mean"] for k in keys], "s--", lw=1.6, color="#2563eb", label="Block Surrogate (b=8)")
    ax.plot(rrs, [sw[k]["det_phase_mean"] for k in keys], "^--", lw=1.6, color="#d97706", label="FFT Phase Surrogate")
    ax.plot(rrs, [sw[k]["det_shuf_mean"] for k in keys], "x:", lw=1.5, color="#dc2626", label="IID Shuffle Null")
    ax.axvspan(0.03, 0.05, color="#10b981", alpha=0.14, label="Recommended band (0.03–0.05)")
    ax.set_xlabel("Target Recurrence Rate (RR)"); ax.set_ylabel("Determinism (DET)")
    ax.set_title("A. Determinism Across RR vs Surrogate Nulls")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    z_det = [sw[k]["z_det_vs_phase"] for k in keys]
    auc_det_phase = [sw[k]["auc_det_vs_phase"] for k in keys]
    auc_det_shuf = [sw[k]["auc_det_vs_shuf"] for k in keys]
    ax2 = ax.twinx()
    l1 = ax.plot(rrs, z_det, "o-", lw=2, color="#7c3aed", label="Z-score DET (vs Phase Surr, left)")
    l2 = ax2.plot(rrs, auc_det_phase, "s--", lw=1.7, color="#059669", label="ROC AUC DET (vs Phase, right)")
    l3 = ax2.plot(rrs, auc_det_shuf, "d:", lw=1.7, color="#0284c7", label="ROC AUC DET (vs IID Shuffle, right)")
    ax.axvspan(0.03, 0.05, color="#10b981", alpha=0.14)
    ax.set_xlabel("Target Recurrence Rate (RR)"); ax.set_ylabel("Z-score (Real vs Phase Surr)")
    ax2.set_ylabel("ROC AUC"); ax2.set_ylim(0.5, 1.04)
    ax.set_title("B. Statistical Separability vs Target RR"); ax.grid(alpha=0.3)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.4, loc="upper right", framealpha=0.92)

    ax = axes[1, 0]
    ax.plot(rrs, [sw[k]["spearman_det_vs_rr05"] for k in keys], "o-", lw=2, color="#111827", label="Spearman(DET vs RR=0.05)")
    ax.plot(rrs, [sw[k]["spearman_lam_vs_rr05"] for k in keys], "s--", lw=1.8, color="#2563eb", label="Spearman(LAM vs RR=0.05)")
    ax.axvspan(0.03, 0.05, color="#10b981", alpha=0.14)
    ax.axhline(0.90, color="#6b7280", linestyle=":", lw=1)
    ax.set_xlabel("Target Recurrence Rate (RR)"); ax.set_ylabel("Rank Correlation vs RR=0.05")
    ax.set_ylim(0.4, 1.03); ax.set_title("C. Ranking Invariance Across Thresholds")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 1]
    l4 = ax.plot(rrs, [sw[k]["n_diag_lines_mean"] for k in keys], "o-", lw=2, color="#b91c1c", label="Mean Diagonal Lines (left)")
    ax_r = ax.twinx()
    l5 = ax_r.plot(rrs, [sw[k]["tt_real_mean"] for k in keys], "s--", lw=1.8, color="#0f766e", label="Trapping Time TT (right)")
    ax.axvspan(0.03, 0.05, color="#10b981", alpha=0.14)
    ax.set_xlabel("Target Recurrence Rate (RR)")
    ax.set_ylabel("Mean Diagonal Line Count"); ax_r.set_ylabel("Mean Trapping Time (steps)")
    ax.set_title("D. Finite-Sample Statistics & Saturation"); ax.grid(alpha=0.3)
    ax.legend(l4 + l5, [l.get_label() for l in (l4 + l5)], fontsize=8, loc="upper left")

    fig.suptitle("Justification of Fixed Recurrence Rate (RR = 0.03–0.05): Surrogates & Rank Invariance", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig1_rr_sweep_robustness.png"), dpi=200)

    # Fig 2: Why Fixed eps=0.3 fails
    frows = summary["fixed_eps_diagnostics"]
    soft_rows = [r for r in frows if r["mode"] == "softloop" and r["model"] == "ds15"]
    dim_rows = [r for r in frows if r["id"].startswith("dim_") and (r["id"].endswith("_p0_first") or r["id"].endswith("_p0_last"))]
    fig2 = Figure(figsize=(11.0, 4.8), dpi=200, facecolor="white")
    FigureCanvasAgg(fig2)
    a2 = fig2.subplots(1, 2)
    if soft_rows:
        order_T = ["T1e-9", "T0.2", "T0.3", "T0.5", "T0.7", "T1.0", "T1.4", "T2.0"]
        smap = {r["T"]: r for r in soft_rows}
        ts = [t for t in order_T if t in smap]
        a2[0].plot(range(len(ts)), [smap[t]["rr_at_fixed_0.30"] for t in ts], "o-", lw=2, color="#dc2626", label="Fixed eps = 0.30 (breaks!)")
        a2[0].axhline(0.05, color="#059669", lw=2, ls="--", label="Fixed RR = 0.05 (invariant)")
        a2[0].set_xticks(range(len(ts))); a2[0].set_xticklabels(ts, rotation=25)
        a2[0].set_ylim(-0.04, 1.05); a2[0].set_ylabel("Resulting Recurrence Rate (RR)")
        a2[0].set_title("A. Fixed eps=0.3 Collapses Across Soft-Loop Temperature")
        a2[0].grid(alpha=0.3); a2[0].legend(fontsize=8.5)
    if dim_rows:
        labels = [f"{r['model']}\n({r['layer']})" for r in dim_rows]
        x = np.arange(len(labels))
        a2[1].bar(x - 0.18, [r["q03"] for r in dim_rows], width=0.35, color="#2563eb", label="eps at RR = 0.03")
        a2[1].bar(x + 0.18, [r["q05"] for r in dim_rows], width=0.35, color="#059669", label="eps at RR = 0.05")
        a2[1].axhline(0.30, color="#dc2626", lw=1.6, ls="--", label="Legacy fixed eps = 0.30")
        a2[1].set_xticks(x); a2[1].set_xticklabels(labels, fontsize=7.5, rotation=20)
        a2[1].set_ylabel("Cosine Distance Threshold (eps)")
        a2[1].set_title("B. Adaptive eps Across Model Architectures & Layers")
        a2[1].grid(alpha=0.3, axis="y"); a2[1].legend(fontsize=8)
    fig2.suptitle("Why Quantile Fixed Recurrence Rate Supersedes Fixed Absolute Distance Thresholds", fontsize=11.5, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    fig2.savefig(os.path.join(out_dir, "fig2_fixed_eps_vs_fixed_rr.png"), dpi=200)

    show_rrs = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
    for cname, key_id, fname in [
        ("DeepSeek-1.5B AR (interstellar, Last Layer, N=800)", "long_interstellar_travel", "fig3_visual_rr_strip_ar.png"),
        ("DeepSeek-1.5B Soft Loop T=1.0 (Last Layer, N=800)", "soft_ds15_T1.0", "fig4_visual_rr_strip_softloop.png"),
    ]:
        if key_id not in dist_cache:
            continue
        D = dist_cache[key_id]
        fig3 = Figure(figsize=(14.0, 7.2), dpi=170, facecolor="white")
        FigureCanvasAgg(fig3)
        axs = fig3.subplots(2, 4)
        for ax, rr in zip(axs.ravel(), show_rrs):
            R, info = threshold_matrix(D, target_rr=rr, method="quantile", theiler=1)
            m = compute_rqa(R, theiler=1, symmetric=True)
            ax.imshow(R, cmap="binary", vmin=0, vmax=1, origin="lower", aspect="equal", interpolation="nearest")
            ax.set_title(f"RR={rr:.3f} (eps={info['eps']:.3f})\nDET={m['det']:.2f} LAM={m['lam']:.2f}", fontsize=8.5, fontweight=("bold" if rr in (0.03, 0.05) else "normal"))
            ax.set_xticks([]); ax.set_yticks([])
            if rr in (0.03, 0.05):
                for sp in ax.spines.values():
                    sp.set_edgecolor("#059669"); sp.set_linewidth(2.2)
        fig3.suptitle(f"Visual + Quantitative Tradeoff Across RR: {cname}", fontsize=11, fontweight="bold")
        fig3.tight_layout(rect=[0, 0, 1, 0.92])
        fig3.savefig(os.path.join(out_dir, fname), dpi=170)

    fig5 = Figure(figsize=(11.5, 4.6), dpi=180, facecolor="white")
    FigureCanvasAgg(fig5)
    fig5.subplots_adjust(left=0.06, right=0.98, top=0.75, bottom=0.14, wspace=0.22)
    a5 = fig5.subplots(1, 3)
    for idx_ax, (ax, (lname, lbl)) in enumerate(zip(a5, [("layer0", "Layer 0 (Token Embedding)\nExact token-repeat zeros"), ("first", "Layer 1 (First Transformer Block)\nContextualized initial state"), ("last", "Layer L (Final Block)\nDeep abstract attractor")])):
        k = f"dim_phi4mini_p0_{lname}"
        if k in dist_cache:
            D = dist_cache[k]
            R, info = threshold_matrix(D, target_rr=0.05, method="quantile", theiler=1)
            m = compute_rqa(R, theiler=1, symmetric=True)
            ax.imshow(R, cmap="binary", vmin=0, vmax=1, origin="lower", aspect="equal", interpolation="nearest")
            ax.set_title(f"{lbl}\nzeros={info['frac_near_zero']*100:.2f}% | DET={m['det']:.2f} LAM={m['lam']:.2f}", fontsize=8.5, pad=6)
            ax.set_xlabel("Token index j", fontsize=8.5)
            if idx_ax == 0:
                ax.set_ylabel("Token index i", fontsize=8.5)
    fig5.suptitle("Layer Convention: Why Layer 1 Supersedes Raw Token Embeddings (Layer 0) — Phi-4-mini", fontsize=10.5, fontweight="bold", y=0.96)
    fig5.savefig(os.path.join(out_dir, "fig5_layer0_vs_layer1_vs_last.png"), dpi=180)


def run_study() -> None:
    t0 = time.perf_counter()
    out_dir = os.path.join(REPO_ROOT, "results", "rp_suite", "00_methodology")
    os.makedirs(out_dir, exist_ok=True)
    jobs = _gather_jobs()
    print(f"[methodology] Loaded {len(jobs)} jobs; running with 6 workers...", flush=True)

    rows: List[Dict[str, Any]] = []
    dist_cache: Dict[str, np.ndarray] = {}
    layer01_stats: List[Dict[str, Any]] = []
    fixed_eps_rows: List[Dict[str, Any]] = []
    cos_euc_rows: List[Dict[str, Any]] = []
    theiler_fan_rows: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(_process_one_job, jobs)):
            fr = res["fixed"]
            fixed_eps_rows.append(fr)
            if fr["layer"] in ("layer0", "first", "last") and fr["id"].startswith("dim_"):
                layer01_stats.append(fr)
            rows.extend(res["rows"])
            cos_euc_rows.extend(res["cos_euc"])
            theiler_fan_rows.extend(res["theiler"])
            if res["keep_D"] is not None:
                dist_cache[fr["id"]] = res["keep_D"]
            if (i + 1) % 10 == 0 or (i + 1) == len(jobs):
                print(f"  progress {i + 1}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    csv_path = os.path.join(out_dir, "methodology_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    real_nonctrl = [r for r in rows if r["kind"] == "real" and r["layer"] != "layer0" and r["group"] != "control_randqwen" and r["group"] != "AR_long_loop"]
    phase_rows = [r for r in rows if r["kind"] == "phase_surr" and r["group"] != "control_randqwen" and r["group"] != "AR_long_loop"]
    shuf_rows = [r for r in rows if r["kind"] == "shuffle_surr" and r["group"] != "control_randqwen" and r["group"] != "AR_long_loop"]
    block_rows = [r for r in rows if r["kind"] == "block_surr" and r["group"] != "control_randqwen" and r["group"] != "AR_long_loop"]
    ctrl_rows = [r for r in rows if r["kind"] == "real" and r["group"] == "control_randqwen"]

    sweep_summary: Dict[str, Any] = {}
    ref_det_by_id = {r["id"]: r["det"] for r in real_nonctrl if abs(r["rr_target"] - 0.05) < 1e-6}
    ref_lam_by_id = {r["id"]: r["lam"] for r in real_nonctrl if abs(r["rr_target"] - 0.05) < 1e-6}
    common_ids = sorted(ref_det_by_id.keys())

    for rr in RR_GRID:
        rr_key = f"{rr:.3f}"
        r_real = [r for r in real_nonctrl if abs(r["rr_target"] - rr) < 1e-6]
        r_phase = [r for r in phase_rows if abs(r["rr_target"] - rr) < 1e-6]
        r_shuf = [r for r in shuf_rows if abs(r["rr_target"] - rr) < 1e-6]
        r_block = [r for r in block_rows if abs(r["rr_target"] - rr) < 1e-6]
        r_ctrl = [r for r in ctrl_rows if abs(r["rr_target"] - rr) < 1e-6]

        det_r = np.array([x["det"] for x in r_real])
        det_p = np.array([x["det"] for x in r_phase])
        det_s = np.array([x["det"] for x in r_shuf])
        det_b = np.array([x["det"] for x in r_block])
        lam_r = np.array([x["lam"] for x in r_real])
        lam_p = np.array([x["lam"] for x in r_phase])
        tt_r = np.array([x["tt"] for x in r_real])
        tt_p = np.array([x["tt"] for x in r_phase])
        ndiag_r = np.array([x["n_diag_lines"] for x in r_real])

        cur_det_map = {x["id"]: x["det"] for x in r_real}
        cur_lam_map = {x["id"]: x["lam"] for x in r_real}
        det_c = np.array([x["det"] for x in r_ctrl])

        sweep_summary[rr_key] = {
            "rr": rr,
            "det_real_mean": float(det_r.mean()), "det_real_std": float(det_r.std()),
            "det_phase_mean": float(det_p.mean()), "det_shuf_mean": float(det_s.mean()),
            "det_block_mean": float(det_b.mean()), "det_ctrl_mean": float(det_c.mean()) if det_c.size else None,
            "lam_real_mean": float(lam_r.mean()), "lam_phase_mean": float(lam_p.mean()),
            "tt_real_mean": float(tt_r.mean()), "tt_phase_mean": float(tt_p.mean()),
            "n_diag_lines_mean": float(ndiag_r.mean()),
            "z_det_vs_phase": float((det_r.mean() - det_p.mean()) / max(det_p.std(), 1e-6)),
            "z_lam_vs_phase": float((lam_r.mean() - lam_p.mean()) / max(lam_p.std(), 1e-6)),
            "auc_det_vs_phase": _roc_auc(det_r, det_p),
            "auc_lam_vs_phase": _roc_auc(lam_r, lam_p),
            "auc_det_vs_shuf": _roc_auc(det_r, det_s),
            "auc_real_vs_randqwen": _roc_auc(det_r, det_c) if det_c.size else None,
            "spearman_det_vs_rr05": float(spearmanr([ref_det_by_id[k] for k in common_ids], [cur_det_map[k] for k in common_ids]).statistic),
            "spearman_lam_vs_rr05": float(spearmanr([ref_lam_by_id[k] for k in common_ids], [cur_lam_map[k] for k in common_ids]).statistic),
        }

    rho_cos_euc_det = float(spearmanr([r["cos_det"] for r in cos_euc_rows], [r["euc_det"] for r in cos_euc_rows]).statistic)
    rho_cos_euc_lam = float(spearmanr([r["cos_lam"] for r in cos_euc_rows], [r["euc_lam"] for r in cos_euc_rows]).statistic)
    mean_jac_cos_euc = float(np.mean([r["jaccard_cos_euc"] for r in cos_euc_rows]))

    w1_map = {r["id"]: r for r in theiler_fan_rows if r["method"] == "quantile_w1"}
    theiler_summary = {}
    for meth in ["quantile_w1", "quantile_w2", "quantile_w5", "quantile_w10", "quantile_w20", "fan_w1"]:
        sub = [r for r in theiler_fan_rows if r["method"] == meth]
        ids_m = [r["id"] for r in sub if r["id"] in w1_map]
        rho_d = float(spearmanr([w1_map[i]["det"] for i in ids_m], [r["det"] for r in sub if r["id"] in w1_map]).statistic)
        rho_l = float(spearmanr([w1_map[i]["lam"] for i in ids_m], [r["lam"] for r in sub if r["id"] in w1_map]).statistic)
        theiler_summary[meth] = {
            "det_mean": float(np.mean([r["det"] for r in sub])),
            "lam_mean": float(np.mean([r["lam"] for r in sub])),
            "tt_mean": float(np.mean([r["tt"] for r in sub])),
            "spearman_det_vs_w1": rho_d, "spearman_lam_vs_w1": rho_l,
        }

    summary = {
        "n_trajectories": len(jobs),
        "rr_grid": RR_GRID,
        "sweep_summary": sweep_summary,
        "fixed_eps_diagnostics": fixed_eps_rows,
        "layer01_diagnostics": layer01_stats,
        "cosine_vs_euclidean": {
            "spearman_det": rho_cos_euc_det, "spearman_lam": rho_cos_euc_lam,
            "mean_rp_jaccard": mean_jac_cos_euc, "rows": cos_euc_rows,
        },
        "theiler_and_fan": theiler_summary,
    }
    with open(os.path.join(out_dir, "methodology_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        os.path.join(out_dir, "methodology_data.npz"),
        rr_grid=np.asarray(RR_GRID),
        det_real=np.asarray([sweep_summary[f"{r:.3f}"]["det_real_mean"] for r in RR_GRID]),
        det_phase=np.asarray([sweep_summary[f"{r:.3f}"]["det_phase_mean"] for r in RR_GRID]),
        det_shuf=np.asarray([sweep_summary[f"{r:.3f}"]["det_shuf_mean"] for r in RR_GRID]),
        det_block=np.asarray([sweep_summary[f"{r:.3f}"]["det_block_mean"] for r in RR_GRID]),
        z_det=np.asarray([sweep_summary[f"{r:.3f}"]["z_det_vs_phase"] for r in RR_GRID]),
        auc_det=np.asarray([sweep_summary[f"{r:.3f}"]["auc_det_vs_phase"] for r in RR_GRID]),
        rho_det=np.asarray([sweep_summary[f"{r:.3f}"]["spearman_det_vs_rr05"] for r in RR_GRID]),
    )
    _make_figures(out_dir, summary, dist_cache)
    print(f"[methodology] Completed in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    run_study()
