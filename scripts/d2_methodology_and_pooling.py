"""Comprehensive Correlation Dimension (D2) Methodology, Convergence & Pooling Study.

Directly investigates and produces figures + data for:
  1. Reviewer comment: convergence diagnostics of D2, span, TwoNN, MLE vs N (150 -> 5000).
  2. User question: Data pooling -- pooling K small-perturbation TF/Replay trajectories
     from the same prompt vs diverged AR/SoftLoop trajectories vs M independent prompts
     vs Kantz-Schreiber ensemble-averaged intra-trajectory C(eps) vs synthetic Lorenz controls.
  3. Theiler window W in {0, 1, 5, 20, 50, 200, 500} & Surrogates (Shuffle, Block, FFT Phase).
  4. Cosine vs Euclidean metric & Layer 0 vs Layer 1..L full depth profile (from dim/acts.npz).
  5. Cross-mode & Loop-vs-Replay synthesis across models, temperatures, and Big Spark models.
"""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "16")

import argparse
import csv
import glob
import json
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chaos_llm.d2.engine import (
    analyze_distance_matrix,
    analyze_point_cloud,
    chunked_pooled_correlation_curve,
    correlation_curves_from_distance,
    fit_correlation_dimension,
    local_slope,
    make_synthetic_attractor,
    pairwise_distance,
    typical_scale,
)
from chaos_llm.d2.plotting import save_comparison_overlay_png, save_d2_single_png
from chaos_llm.rp.metrics import make_surrogate


def _safe_npz(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def study_n_convergence(ext_root: str, out_dir: str) -> Dict[str, Any]:
    """Study 1: Dependence of D2, span, TwoNN, MLE on sample size N (150..5000)."""
    ns_grid = [150, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000]
    series_defs: List[Tuple[str, np.ndarray, str, str]] = [
        ("Henon map (true ~1.26)", make_synthetic_attractor("henon", n=5000, seed=0), "#111827", "-"),
        ("Lorenz attractor (true ~2.05)", make_synthetic_attractor("lorenz", n=5000, seed=0), "#059669", "-"),
        ("Gaussian 10D (null)", make_synthetic_attractor("gaussian_10d", n=5000, seed=0), "#6b7280", ":"),
    ]

    # Add real 5000-token and 2000-token trajectories from ext_root
    cand_paths = [
        ("ds15 AR (N=5000)", os.path.join(ext_root, "long_single", "ds15__argmax__interstellar_N5000.npz"), "h_last", "#1d4ed8", "-"),
        ("ds15 SoftLoop T=1 (N=5000)", os.path.join(ext_root, "long_single", "ds15__loop__interstellar_N5000.npz"), "h_last", "#dc2626", "-"),
        ("qwen25 SoftLoop T=1 (N=5000)", os.path.join(ext_root, "long_single", "qwen25__loop__interstellar_N5000.npz"), "h_last", "#d97706", "--"),
        ("randQwen SoftLoop T=1 (N=5000)", os.path.join(ext_root, "long_single", "randqwen_g1.0__loop__interstellar_N5000.npz"), "h_last", "#7c3aed", "--"),
        ("ds15 AR (interstellar, N=2000)", os.path.join(ext_root, "pecs_ds15", "interstellar_propulsion_review.npz"), "h_last", "#0284c7", "-."),
        ("mamba130 AR (history, N=2000)", os.path.join(ext_root, "ar_existing", "mamba130", "ctrl_ar_mamba130", "history_of_computing.npz"), "h_last", "#be123c", ":"),
    ]
    for lbl, p, key, col, ls in cand_paths:
        if os.path.exists(p):
            d = _safe_npz(p)
            X = d[key]
            if X.ndim == 3:
                X = X[0]
            series_defs.append((lbl, X.astype(np.float32), col, ls))

    rows: List[Dict[str, Any]] = []
    fig = Figure(figsize=(12.2, 8.2), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)

    long_slope_curves: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for lbl, Xfull, col, ls in series_defs:
        max_n = Xfull.shape[0]
        ns_here = [n for n in ns_grid if n <= max_n]
        if max_n >= 4500:
            D_full = pairwise_distance(Xfull[:max_n], metric="euclidean")
        else:
            D_full = pairwise_distance(Xfull, metric="euclidean")

        d2s, spans, twonns, mles, ns_ok = [], [], [], [], []
        for n in ns_here:
            res = analyze_distance_matrix(D_full[:n, :n], theilers=(0, 50), n_eps=90, primary_theiler=50, compute_nn=True)
            f = res["fit"]
            ns_ok.append(n)
            d2s.append(f["d2"])
            spans.append(f["strict_decades"])
            twonns.append(res["twonn"]["mle"])
            mles.append(res["mle"].get("10", float("nan")))
            rows.append({
                "series": lbl, "N": n, "d2": f["d2"], "fit_decades": f["fit_decades"],
                "strict_decades": f["strict_decades"], "r2": f["r2"],
                "twonn": res["twonn"]["mle"], "mle10": res["mle"].get("10", float("nan")),
                "quality_flag": f["quality_flag"], "is_loop": res["loop"]["is_loop"],
            })
            if lbl.startswith("ds15 AR (N=5000)") and n in (300, 1000, 2500, 5000):
                ok = res["curves"][res["primary_theiler"]] > 0
                long_slope_curves.append((n, res["eps_rel"][ok], res["slope_prim"]))

        axs[0, 0].semilogx(ns_ok, d2s, "o" + ls, color=col, lw=1.6, ms=4, label=lbl)
        axs[0, 1].semilogx(ns_ok, spans, "o" + ls, color=col, lw=1.6, ms=4, label=lbl)
        axs[1, 0].semilogx(ns_ok, twonns, "o" + ls, color=col, lw=1.6, ms=4, label=lbl)

    ns_ref = np.geomspace(150, 5000, 50)
    axs[0, 0].semilogx(ns_ref, 2.0 * np.log10(ns_ref), "k--", lw=1.8, label="Eckmann-Ruelle 2 log10(N)")
    axs[0, 0].set_xlabel("Sample Size N (tokens / steps)")
    axs[0, 0].set_ylabel(r"Fitted $\hat{D}_2$")
    axs[0, 0].set_title(r"A. Correlation Dimension $\hat{D}_2(N)$ vs Sample Size")
    axs[0, 0].set_ylim(0, 16)
    axs[0, 0].grid(True, which="both", alpha=0.25)
    axs[0, 0].legend(fontsize=6.6, loc="upper left", ncol=1)

    axs[0, 1].axhline(0.40, color="#059669", ls="--", lw=1.3, label="0.40-decade scaling minimum")
    axs[0, 1].set_xlabel("Sample Size N (tokens / steps)")
    axs[0, 1].set_ylabel(r"Admissible Span $\log_{10}(\varepsilon_{0.10}/\varepsilon_{10/N})$ (decades)")
    axs[0, 1].set_title("B. Usable Scaling Window Width vs N")
    axs[0, 1].grid(True, which="both", alpha=0.25)
    axs[0, 1].legend(fontsize=6.8, loc="upper left")

    axs[1, 0].set_xlabel("Sample Size N (tokens / steps)")
    axs[1, 0].set_ylabel("TwoNN Intrinsic Dimension")
    axs[1, 0].set_title("C. Nearest-Neighbor TwoNN(N) Convergence")
    axs[1, 0].set_ylim(0, 14)
    axs[1, 0].grid(True, which="both", alpha=0.25)

    for idx_c, (n_val, er, slp) in enumerate(long_slope_curves):
        col_c = ["#9ca3af", "#3b82f6", "#059669", "#dc2626"][idx_c % 4]
        fin = np.isfinite(slp)
        axs[1, 1].semilogx(er[fin], slp[fin], color=col_c, lw=1.6, label=f"N={n_val}")
    axs[1, 1].axhline(2.0 * np.log10(5000), color="#7c3aed", ls=":", lw=1.2, label=f"ER(5000)={2*np.log10(5000):.1f}")
    axs[1, 1].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$")
    axs[1, 1].set_ylabel(r"Local Slope $d\log C / d\log\varepsilon$")
    axs[1, 1].set_title("D. DeepSeek-1.5B AR Local Slope Across N = 300 -> 5000")
    axs[1, 1].set_ylim(0, 18)
    axs[1, 1].xaxis.set_minor_formatter(NullFormatter())
    axs[1, 1].grid(True, which="both", alpha=0.25)
    axs[1, 1].legend(fontsize=7.8)

    fig.suptitle("Convergence Diagnostics for Correlation Dimension: Dependence on Sample Size N (150 to 5,000)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out_dir, "fig1_n_convergence_diagnostics.png"), dpi=160)
    return {"n_convergence_rows": rows}


def _eval_pooled_cloud(
    trajs: List[np.ndarray],
    theiler: int = 50,
    mode: str = "all",
    n_eps: int = 95,
) -> Dict[str, Any]:
    """Compute exact C(eps) and fit D2 on pooled list of [N_k, D] trajectories."""
    X = np.vstack(trajs).astype(np.float64)
    traj_ids = np.concatenate([np.full(len(t), i, dtype=np.int32) for i, t in enumerate(trajs)])
    n_tot = X.shape[0]
    # Estimate d_typ from 600-point random subsample
    rng = np.random.default_rng(0)
    sub_idx = rng.choice(n_tot, size=min(600, n_tot), replace=False)
    D_sub = pairwise_distance(X[sub_idx], metric="euclidean")
    d_typ = typical_scale(D_sub)

    iu = np.triu_indices(len(sub_idx), k=1)
    vals_sub = D_sub[iu]
    pos_sub = vals_sub[vals_sub > 1e-12]
    lo = max(min(float(np.quantile(pos_sub, 0.001)) * 0.7 if pos_sub.size else d_typ * 1e-3, d_typ * 5e-3), d_typ * 1e-4)
    hi = max(float(np.quantile(vals_sub, 0.995)) * 1.05, d_typ * 1.8)
    eps = np.geomspace(lo, hi, n_eps)

    C, n_valid = chunked_pooled_correlation_curve(X, eps, traj_ids=traj_ids, theiler=theiler, metric="euclidean", chunk=1024, mode=mode)
    fit = fit_correlation_dimension(n_tot, n_valid, eps, C, is_loop=False)
    _, slp = local_slope(eps, C)
    return {
        "n": n_tot, "n_trajs": len(trajs), "n_valid_pairs": n_valid, "d_typ": d_typ,
        "eps": eps, "eps_rel": eps / d_typ, "primary_theiler": theiler,
        "curves": {theiler: C}, "slope_prim": slp, "fit": fit,
        "loop": {"is_loop": False, "period": None, "prominence": 1.0, "coverage": 0.0, "rel_nearest": 0.5},
        "twonn": {"mle": float("nan")}, "mle": {},
    }


def study_pooling_experiments(ext_root: str, out_dir: str, creative_pool_dir: str) -> Dict[str, Any]:
    """Study 2: Rigorous test of pooling perturbed trajectories vs independent prompts."""
    os.makedirs(creative_pool_dir, exist_ok=True)
    pool_rows: List[Dict[str, Any]] = []

    # --- A. Synthetic Lorenz control: 10 independent ICs vs 10 tiny-perturbation copies (delta=0.02) ---
    lor_ind = [make_synthetic_attractor("lorenz", n=500, seed=10 + i) for i in range(10)]
    base_lor = make_synthetic_attractor("lorenz", n=500, seed=0)
    rng = np.random.default_rng(7)
    lor_tube = [base_lor + 0.03 * rng.standard_normal(base_lor.shape) for _ in range(10)]

    r_lor_1 = _eval_pooled_cloud([base_lor], theiler=20, mode="all")
    r_lor_ind = _eval_pooled_cloud(lor_ind, theiler=20, mode="all")
    r_lor_tube = _eval_pooled_cloud(lor_tube, theiler=20, mode="all")
    r_lor_cross = _eval_pooled_cloud(lor_ind, theiler=20, mode="cross_only")
    save_comparison_overlay_png(
        [
            ("Single traj (N=500)", r_lor_1, "#6b7280", ":"),
            ("10 indep ICs (N=5000)", r_lor_ind, "#059669", "-"),
            ("10 indep Cross-pairs only", r_lor_cross, "#2563eb", "--"),
            ("10 perturbed copies d=0.03 (tube!)", r_lor_tube, "#dc2626", "-."),
        ],
        os.path.join(creative_pool_dir, "pool_synthetic_lorenz_indep_vs_perturbed.png"),
        title="Synthetic Proof: Pooling Independent Trajectories vs Perturbed Copies (Lorenz)",
        subtitle=f"Indep D2={r_lor_ind['fit']['d2']:.2f} (true ~2.05) | Perturbed-tube D2={r_lor_tube['fit']['d2']:.2f}",
    )

    # --- B. LLM K=16 Perturbed-Ensemble Pooling across Modes (ds15 & qwen25) ---
    ens_results: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for mkey in ("ds15", "qwen25"):
        for fname, label in [
            ("tf_k16_r0.01.npz", f"{mkey} TF r=0.01"),
            ("tf_k16_r0.3.npz", f"{mkey} TF r=0.30"),
            ("replay_k16_r0.3.npz", f"{mkey} Replay r=0.30"),
            ("softloop_k16_r0.3.npz", f"{mkey} SoftLoop r=0.30"),
            ("ar_k16_r0.25.npz", f"{mkey} AR r=0.25"),
        ]:
            fpath = os.path.join(ext_root, "pooling_ensembles", mkey, fname)
            if not os.path.exists(fpath):
                continue
            d = _safe_npz(fpath)
            H = d["h_last"].astype(np.float32)  # [17, 800, D]
            ens_results[label] = {}
            entries_ov = []
            cols_k = {1: "#6b7280", 2: "#2563eb", 4: "#059669", 8: "#d97706", 16: "#dc2626"}
            for K in (1, 2, 4, 8, 16):
                trajs = [H[i] for i in range(1, K + 1)] if K > 1 else [H[0]]
                res_k = _eval_pooled_cloud(trajs, theiler=50, mode="all")
                ens_results[label][K] = res_k
                pool_rows.append({
                    "experiment": label, "kind": "perturbed_ensemble", "K": K, "N_total": res_k["n"],
                    "mode": "all", "d2": res_k["fit"]["d2"], "strict_decades": res_k["fit"]["strict_decades"],
                    "two_reg": res_k["fit"]["has_two_regimes"], "d2_low": res_k["fit"]["d2_low"], "d2_bulk": res_k["fit"]["d2_bulk"],
                })
                entries_ov.append((f"K={K} (N={res_k['n']})", res_k, cols_k[K], "-"))
            # Also K=16 cross_only vs intra_only
            res_cross = _eval_pooled_cloud([H[i] for i in range(1, 17)], theiler=50, mode="cross_only")
            res_intra = _eval_pooled_cloud([H[i] for i in range(1, 17)], theiler=50, mode="intra_only")
            entries_ov.append(("K=16 Cross-pairs only", res_cross, "#7c3aed", "--"))
            entries_ov.append(("K=16 Intra-traj avg", res_intra, "#111827", ":"))
            save_comparison_overlay_png(
                entries_ov,
                os.path.join(creative_pool_dir, f"pool_{mkey}_{fname.replace('.npz','')}.png"),
                title=f"Pooling Experiment: {label} (K=1..16 Perturbed Trajectories)",
                subtitle=f"K=1 D2={ens_results[label][1]['fit']['d2']:.2f} vs K=16 All D2={ens_results[label][16]['fit']['d2']:.2f} vs Intra D2={res_intra['fit']['d2']:.2f}",
            )

    # --- C. Independent-Prompt Pooling (ds15 pecs_ds15: 12 prompts -> N~23,000, and ds15 tf_extra: 13 prompts -> N~11,700) ---
    pecs_files = sorted(glob.glob(os.path.join(ext_root, "pecs_ds15", "*.npz")))
    pecs_trajs = [_safe_npz(f)["h_last"].astype(np.float32) for f in pecs_files]
    prompt_pool_res: Dict[int, Dict[str, Any]] = {}
    if len(pecs_trajs) >= 4:
        ov_p = []
        for M, col in [(1, "#6b7280"), (2, "#2563eb"), (4, "#059669"), (8, "#d97706"), (len(pecs_trajs), "#dc2626")]:
            rm = _eval_pooled_cloud(pecs_trajs[:M], theiler=50, mode="all")
            prompt_pool_res[M] = rm
            pool_rows.append({
                "experiment": "ds15_pecs_prompts", "kind": "independent_prompts", "K": M, "N_total": rm["n"],
                "mode": "all", "d2": rm["fit"]["d2"], "strict_decades": rm["fit"]["strict_decades"],
                "two_reg": rm["fit"]["has_two_regimes"], "d2_low": rm["fit"]["d2_low"], "d2_bulk": rm["fit"]["d2_bulk"],
            })
            ov_p.append((f"M={M} prompts (N={rm['n']})", rm, col, "-"))
        rm_cross = _eval_pooled_cloud(pecs_trajs, theiler=50, mode="cross_only")
        rm_intra = _eval_pooled_cloud(pecs_trajs, theiler=50, mode="intra_only")
        ov_p.append(("All 12 Cross-prompt only", rm_cross, "#7c3aed", "--"))
        ov_p.append(("All 12 Intra-prompt avg", rm_intra, "#111827", ":"))
        save_comparison_overlay_png(
            ov_p,
            os.path.join(creative_pool_dir, "pool_ds15_12_independent_prompts.png"),
            title=f"Pooling Independent Prompts: ds15 AR (M=1..{len(pecs_trajs)} prompts, N={rm['n']})",
            subtitle=f"M=1 D2={prompt_pool_res[1]['fit']['d2']:.2f} | M=12 All D2={rm['fit']['d2']:.2f} | Intra-avg D2={rm_intra['fit']['d2']:.2f}",
        )

        # Filter out looping prompts to test pooling clean non-looping prompts only
        clean_trajs = []
        for t_arr in pecs_trajs:
            chk = analyze_point_cloud(t_arr[:1000], metric="euclidean", theilers=(0, 50), primary_theiler=50, compute_nn=False)
            if not chk["loop"]["is_loop"]:
                clean_trajs.append(t_arr)
        if len(clean_trajs) >= 3:
            r_cl1 = _eval_pooled_cloud(clean_trajs[:1], theiler=50, mode="all")
            r_clm = _eval_pooled_cloud(clean_trajs, theiler=50, mode="all")
            r_cli = _eval_pooled_cloud(clean_trajs, theiler=50, mode="intra_only")
            pool_rows.append({
                "experiment": "ds15_pecs_nonloop_only", "kind": "independent_clean_prompts", "K": len(clean_trajs),
                "N_total": r_clm["n"], "mode": "all", "d2": r_clm["fit"]["d2"],
                "strict_decades": r_clm["fit"]["strict_decades"], "two_reg": r_clm["fit"]["has_two_regimes"],
                "d2_low": r_clm["fit"]["d2_low"], "d2_bulk": r_clm["fit"]["d2_bulk"],
            })
            save_comparison_overlay_png(
                [
                    (f"1 clean prompt (N={r_cl1['n']})", r_cl1, "#6b7280", ":"),
                    (f"{len(clean_trajs)} clean pooled (N={r_clm['n']})", r_clm, "#059669", "-"),
                    (f"{len(clean_trajs)} clean intra-avg", r_cli, "#2563eb", "--"),
                ],
                os.path.join(creative_pool_dir, "pool_ds15_clean_nonloop_prompts.png"),
                title=f"Pooling Only Non-Loop Prompts ({len(clean_trajs)} prompts, N={r_clm['n']})",
                subtitle=f"1 prompt D2={r_cl1['fit']['d2']:.2f} | Pooled D2={r_clm['fit']['d2']:.2f} ({r_clm['fit']['strict_decades']:.2f} dec) | Intra D2={r_cli['fit']['d2']:.2f}",
            )

    # --- Master Methodology Figure 2: Pooling Comparison ---
    fig = Figure(figsize=(12.4, 8.2), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)

    # Panel A: Synthetic Lorenz
    ax = axs[0, 0]
    for lbl, r, col, ls in [
        ("1 traj (N=500)", r_lor_1, "#6b7280", ":"),
        ("10 indep ICs (N=5000)", r_lor_ind, "#059669", "-"),
        ("10 perturbed copies (d=0.03)", r_lor_tube, "#dc2626", "-."),
    ]:
        ok = r["curves"][20] > 0
        ax.loglog(r["eps_rel"][ok], r["curves"][20][ok], ls, color=col, lw=1.7, label=f"{lbl} (D2={r['fit']['d2']:.2f})")
    ax.set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$"); ax.set_ylabel(r"$C(\varepsilon)$")
    ax.set_title("A. Lorenz Proof: Independent ICs vs Perturbed Copies")
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(True, which="both", alpha=0.22); ax.legend(fontsize=7.3)

    # Panel B: ds15 TF perturbed pooling (K=1 vs K=16) vs Replay vs SoftLoop
    ax = axs[0, 1]
    for lbl_k, col, ls in [
        ("ds15 TF r=0.01", "#2563eb", "-"),
        ("ds15 TF r=0.30", "#059669", "-"),
        ("ds15 SoftLoop r=0.30", "#dc2626", "--"),
        ("ds15 AR r=0.25", "#d97706", "-."),
    ]:
        if lbl_k in ens_results:
            ks = sorted(ens_results[lbl_k].keys())
            ax.plot([ens_results[lbl_k][k]["n"] for k in ks], [ens_results[lbl_k][k]["fit"]["strict_decades"] for k in ks], "o" + ls, color=col, lw=1.6, ms=4.5, label=lbl_k)
    if prompt_pool_res:
        ms = sorted(prompt_pool_res.keys())
        ax.plot([prompt_pool_res[m]["n"] for m in ms], [prompt_pool_res[m]["fit"]["strict_decades"] for m in ms], "s-", color="#111827", lw=1.8, ms=5, label="ds15 12 Indep Prompts (AR)")
    ax.axhline(0.40, color="#6b7280", ls=":", lw=1.2, label="0.40-dec scaling target")
    ax.set_xscale("log")
    ax.set_xlabel("Pooled Total Points N"); ax.set_ylabel("Admissible Scaling Span (decades)")
    ax.set_title("B. Does Pooling Perturbed Trajectories Widen the Scaling Window?")
    ax.grid(True, which="both", alpha=0.22); ax.legend(fontsize=7.0)

    # Panel C: TF r=0.30 tube effect in local slope (K=1 vs K=16)
    ax = axs[1, 0]
    if "ds15 TF r=0.30" in ens_results:
        for k, col, ls in [(1, "#6b7280", ":"), (4, "#2563eb", "--"), (16, "#dc2626", "-")]:
            rk = ens_results["ds15 TF r=0.30"][k]
            ok = rk["curves"][50] > 0
            fin = np.isfinite(rk["slope_prim"])
            ax.semilogx(rk["eps_rel"][ok][fin], rk["slope_prim"][fin], ls, color=col, lw=1.6, label=f"TF K={k} (N={rk['n']})")
    ax.set_ylim(0, 18); ax.set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$"); ax.set_ylabel("Local Slope")
    ax.set_title("C. TF Perturbed Pooling: Tube Distortion at Small Scales, No Bulk Gain")
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(True, which="both", alpha=0.22); ax.legend(fontsize=7.8)

    # Panel D: Independent Prompt Pooling (C(eps) for M=1..12 prompts, N=2000..23000)
    ax = axs[1, 1]
    if prompt_pool_res:
        for m, col in [(1, "#6b7280"), (4, "#2563eb"), (len(pecs_trajs), "#dc2626")]:
            rm = prompt_pool_res[m]
            ok = rm["curves"][50] > 0
            ax.loglog(rm["eps_rel"][ok], rm["curves"][50][ok], color=col, lw=1.7, label=f"M={m} prompts (N={rm['n']}, D2={rm['fit']['d2']:.2f})")
    ax.set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$"); ax.set_ylabel(r"$C(\varepsilon)$")
    ax.set_title("D. Pooling Distinct Prompts Lowers Depletion Floor 10/N")
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(True, which="both", alpha=0.22); ax.legend(fontsize=7.3)

    fig.suptitle("Data Pooling Study: When Pooling Multiple Trajectories Helps vs Distorts D2", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out_dir, "fig2_pooling_perturbed_vs_prompts.png"), dpi=160)
    return {"pooling_rows": pool_rows}


def study_theiler_surrogates_and_layers(ext_root: str, out_dir: str, creative_layer_dir: str) -> Dict[str, Any]:
    """Study 3 & 4: Theiler window, Surrogates, Cosine vs Euclidean, and Layer 0..L profile."""
    os.makedirs(creative_layer_dir, exist_ok=True)
    # --- Fig 3: Theiler W & Surrogates ---
    sample_ar = os.path.join(ext_root, "pecs_ds15", "interstellar_propulsion_review.npz")
    sample_loop = os.path.join(ext_root, "pecs_ds15", "cybersecurity_threats_defenses.npz")
    X_ar = _safe_npz(sample_ar)["h_last"][:1200].astype(np.float32) if os.path.exists(sample_ar) else make_synthetic_attractor("lorenz", 1200)
    X_lp = _safe_npz(sample_loop)["h_last"][:1200].astype(np.float32) if os.path.exists(sample_loop) else make_synthetic_attractor("limit_cycle_drift", 1200)

    fig = Figure(figsize=(12.0, 4.6), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    axs = fig.subplots(1, 2)

    D_ar = pairwise_distance(X_ar, metric="euclidean")
    r_ar = analyze_distance_matrix(D_ar, theilers=(0, 1, 10, 50, 200), primary_theiler=50, compute_nn=False)
    for w, col, ls in [(0, "#9ca3af", ":"), (1, "#6b7280", "-."), (10, "#2563eb", "--"), (50, "#059669", "-"), (200, "#dc2626", "-")]:
        ok = r_ar["curves"][w] > 0
        _, sl = local_slope(r_ar["eps"], r_ar["curves"][w])
        fin = np.isfinite(sl)
        axs[0].semilogx(r_ar["eps_rel"][ok][fin], sl[fin], ls, color=col, lw=1.5, label=f"Theiler W={w}")
    axs[0].set_ylim(0, 18); axs[0].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$"); axs[0].set_ylabel("Local Slope")
    axs[0].set_title("A. Effect of Theiler Window W (ds15 AR, N=1200)")
    axs[0].xaxis.set_minor_formatter(NullFormatter()); axs[0].grid(True, which="both", alpha=0.22); axs[0].legend(fontsize=7.5)

    # Surrogates on loop vs healthy AR
    for lbl, X, col, ls in [
        ("Real AR (interstellar)", X_ar, "#1d4ed8", "-"),
        ("Phase Surrogate (AR)", make_surrogate(X_ar, "phase", seed=1), "#0284c7", "--"),
        ("IID Shuffle (AR, W=50)", make_surrogate(X_ar, "shuffle", seed=2), "#6b7280", ":"),
        ("Real Loop (cybersecurity)", X_lp, "#dc2626", "-"),
        ("Phase Surrogate (Loop)", make_surrogate(X_lp, "phase", seed=3), "#d97706", "--"),
    ]:
        rr = analyze_point_cloud(X, metric="euclidean", theilers=(0, 50), primary_theiler=50, compute_nn=False)
        ok = rr["curves"][50] > 0
        axs[1].loglog(rr["eps_rel"][ok], rr["curves"][50][ok], ls, color=col, lw=1.6, label=f"{lbl} (D2={rr['fit']['d2']:.2f})")
    axs[1].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$"); axs[1].set_ylabel(r"$C(\varepsilon)$")
    axs[1].set_title("B. Real Trajectories vs Phase-Randomized & Shuffled Nulls (W=50)")
    axs[1].xaxis.set_minor_formatter(NullFormatter()); axs[1].grid(True, which="both", alpha=0.22); axs[1].legend(fontsize=7.2)

    fig.suptitle("Theiler Window & Surrogate Controls: Separating Temporal Smoothness from True Geometry", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(out_dir, "fig3_theiler_and_surrogates.png"), dpi=160)

    # --- Fig 4: Full Layer-by-Layer Depth Profile (dim/acts.npz) + Cosine vs Euclidean ---
    dim_dirs = sorted(glob.glob(os.path.join(REPO_ROOT, "results", "local_data", "dim", "*")))
    layer_rows = []
    fig4 = Figure(figsize=(12.2, 4.8), dpi=160, facecolor="white")
    FigureCanvasAgg(fig4)
    a4 = fig4.subplots(1, 2)

    m_cols = {"deepseek": "#1d4ed8", "phi4mini": "#059669", "qwen3_4b": "#dc2626", "qwen3_5": "#d97706"}
    for mdir in dim_dirs:
        af = os.path.join(mdir, "acts.npz")
        if not os.path.exists(af):
            continue
        mname = os.path.basename(mdir)
        d = _safe_npz(af)
        acts = d["acts"]  # [3 prompts, L+1 layers, 400, D]
        nL = acts.shape[1]
        d2_euc_l, twonn_l, depth_frac = [], [], []
        for li in range(nL):
            # Evaluate on prompt 0 (and average over 3 prompts at key layers)
            vals_d2, vals_2nn = [], []
            for pi in range(acts.shape[0]):
                rr = analyze_point_cloud(acts[pi, li], metric="euclidean", theilers=(0, 30), primary_theiler=30, compute_nn=True)
                vals_d2.append(rr["fit"]["d2"])
                vals_2nn.append(rr["twonn"]["mle"])
            depth_frac.append(li / max(nL - 1, 1))
            d2_euc_l.append(float(np.nanmedian(vals_d2)))
            twonn_l.append(float(np.nanmedian(vals_2nn)))
            layer_rows.append({"model": mname, "layer": li, "depth_frac": depth_frac[-1], "d2_median": d2_euc_l[-1], "twonn_median": twonn_l[-1]})

        col = m_cols.get(mname, "#111827")
        a4[0].plot(depth_frac, d2_euc_l, "o-", ms=3, lw=1.6, color=col, label=mname)
        a4[1].plot(depth_frac, twonn_l, "o-", ms=3, lw=1.6, color=col, label=mname)

    a4[0].set_xlabel(r"Normalized Depth $\ell / L$ (0 = Token Emb, 1 = Last Block)"); a4[0].set_ylabel(r"Median Fitted $\hat{D}_2$")
    a4[0].set_title(r"A. $\hat{D}_2$ Across All Transformer Layers (N=400)")
    a4[0].grid(alpha=0.25); a4[0].legend(fontsize=8)
    a4[1].set_xlabel(r"Normalized Depth $\ell / L$"); a4[1].set_ylabel("Median TwoNN Intrinsic Dimension")
    a4[1].set_title("B. Local Intrinsic Dimension (TwoNN) Across All Layers")
    a4[1].grid(alpha=0.25); a4[1].legend(fontsize=8)
    fig4.suptitle("Layer-by-Layer Dimensionality Profile (Layer 0 Token Embeddings -> Layer 1 -> Final Block)", fontsize=11, fontweight="bold")
    fig4.tight_layout(rect=[0, 0, 1, 0.92])
    fig4.savefig(os.path.join(out_dir, "fig4_layer_depth_profile.png"), dpi=160)
    shutil_copy = os.path.join(creative_layer_dir, "all_models_layer_depth_profile.png")
    fig4.savefig(shutil_copy, dpi=160)

    # --- Fig 4b: Euclidean vs Cosine (1 - cos) vs Chord Cosine sqrt(2*(1-cos)) ---
    D_cos = pairwise_distance(X_ar, metric="cosine")
    D_chord = np.sqrt(np.maximum(2.0 * D_cos, 0.0)).astype(np.float32)
    r_euc = analyze_distance_matrix(D_ar, theilers=(0, 50), primary_theiler=50, compute_nn=True)
    r_cos = analyze_distance_matrix(D_cos, theilers=(0, 50), primary_theiler=50, compute_nn=True)
    r_chd = analyze_distance_matrix(D_chord, theilers=(0, 50), primary_theiler=50, compute_nn=True)
    save_comparison_overlay_png(
        [
            (f"Euclidean (D2={r_euc['fit']['d2']:.2f})", r_euc, "#1d4ed8", "-"),
            (f"Chord sqrt(2(1-cos)) (D2={r_chd['fit']['d2']:.2f})", r_chd, "#059669", "--"),
            (f"Cosine 1-cos (D2={r_cos['fit']['d2']:.2f})", r_cos, "#dc2626", "-."),
        ],
        os.path.join(out_dir, "fig4b_euclidean_vs_cosine_halving.png"),
        title="Metric Choice Matters: Cosine (1 - cos) Halves D2 vs Euclidean & Chord Distance",
        subtitle=(
            f"Since 1 - cos(theta) ~ theta^2/2, exponents halve: "
            f"TwoNN Euc={r_euc['twonn']['mle']:.2f}, Chord={r_chd['twonn']['mle']:.2f}, Cos={r_cos['twonn']['mle']:.2f}"
        ),
    )
    return {"layer_rows": layer_rows}


def study_cross_mode_synthesis(suite_root: str, out_dir: str) -> Dict[str, Any]:
    """Study 5: Summarize the full 1,000+ catalog across models, modes, controls, and loop-vs-replay."""
    cat_path = os.path.join(suite_root, "06_data_for_pdf", "d2_catalog.json")
    if not os.path.exists(cat_path):
        return {}
    cat = json.load(open(cat_path, encoding="utf-8"))
    recs = cat["records"]
    single = [r for r in recs if r["category"] == "single_d2" and r["layer"] in ("first", "last")]
    lr_rows = [r for r in recs if r["category"] == "loop_vs_replay" and r["layer"] == "last"]

    fig = Figure(figsize=(12.6, 8.2), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)

    # Panel A: D2 by Generation Mode (Last layer, trained models)
    ax = axs[0, 0]
    mode_groups = [
        ("ar_greedy", "AR Greedy"),
        ("free_run_ar", "AR Free-Run"),
        ("teacher_forced", "Teacher-Forced"),
        ("soft_loop", "Closed Soft-Loop"),
        ("replay", "Replay"),
        ("crn", "CRN"),
        ("ind", "Ind Sampling"),
    ]
    data_a, lbls_a = [], []
    for mk, ml in mode_groups:
        vals = [float(r["d2"]) for r in single if not r["is_control"] and r["mode"] == mk and np.isfinite(r["d2"])]
        if vals:
            data_a.append(vals)
            lbls_a.append(f"{ml}\n(n={len(vals)})")
    if data_a:
        bp = ax.boxplot(data_a, tick_labels=lbls_a, patch_artist=True, widths=0.55)
        for patch in bp["boxes"]:
            patch.set_facecolor("#93c5fd")
    ax.set_ylabel(r"Fitted $\hat{D}_2$ (Last Layer)")
    ax.set_title("A. Trained LLMs: D2 Distribution by Generation Mode")
    ax.tick_params(axis="x", labelsize=7.5, rotation=18)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(alpha=0.25, axis="y")

    # Panel B: Closed Loop vs Replay D2 scatter (matched orbits!)
    ax = axs[0, 1]
    if lr_rows:
        trained_lr = [r for r in lr_rows if not r["is_control"] and np.isfinite(r["d2"]) and np.isfinite(r.get("replay_d2", np.nan))]
        ctrl_lr = [r for r in lr_rows if r["is_control"] and np.isfinite(r["d2"]) and np.isfinite(r.get("replay_d2", np.nan))]
        if trained_lr:
            ax.scatter([r["replay_d2"] for r in trained_lr], [r["d2"] for r in trained_lr], s=26, alpha=0.75, c="#dc2626", label=f"Trained LLMs (n={len(trained_lr)})")
        if ctrl_lr:
            ax.scatter([r["replay_d2"] for r in ctrl_lr], [r["d2"] for r in ctrl_lr], s=26, alpha=0.75, c="#2563eb", marker="^", label=f"Controls (n={len(ctrl_lr)})")
        lim = max(14.0, max([r["d2"] for r in lr_rows if np.isfinite(r["d2"])] + [10.0]))
        ax.plot([0, lim], [0, lim], "k--", lw=1.1, label="Loop D2 = Replay D2")
        ax.set_xlabel(r"Replay $\hat{D}_2$"); ax.set_ylabel(r"Closed Soft-Loop $\hat{D}_2$")
        ax.set_title("B. Closed Soft-Loop vs Network-Only Replay (Matched Orbits)")
        ax.legend(fontsize=7.8); ax.grid(alpha=0.25)

    # Panel C: Trained Models vs Controls vs Spark Big Models (AR Last Layer)
    ax = axs[1, 0]
    ar_last = [r for r in single if r["layer"] == "last" and r["mode"] in ("ar_greedy", "ar_pecs", "free_run_ar") and np.isfinite(r["d2"])]
    by_m: Dict[str, List[float]] = {}
    for r in ar_last:
        by_m.setdefault(r["model"], []).append(float(r["d2"]))
    pref = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "DeepSeek-14B", "Qwen3-14B", "Phi-4-14B", "Qwen3.5-9B", "mamba130", "mamba370", "mamba790", "pythia410", "pythia410_step0", "randqwen_g1.0"]
    ms = [m for m in pref if m in by_m]
    meds = [float(np.median(by_m[m])) for m in ms]
    cols = ["#dc2626" if (m.startswith(("mamba", "pythia", "randqwen"))) else ("#059669" if "B" in m else "#1d4ed8") for m in ms]
    x = np.arange(len(ms))
    ax.bar(x, meds, color=cols, alpha=0.88)
    ax.set_xticks(x); ax.set_xticklabels(ms, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel(r"Median AR $\hat{D}_2$ (Last Layer)")
    ax.set_title("C. AR D2 Across Models: Small (blue), Big 9B-14B (green), Controls (red)")
    ax.grid(alpha=0.25, axis="y")

    # Panel D: Pre-loop truncation effect on D2
    ax = axs[1, 1]
    trunc = [r for r in recs if r["category"] == "truncated_pre_loop" and np.isfinite(r.get("full_d2", np.nan)) and np.isfinite(r["d2"])]
    if trunc:
        ax.scatter([r["full_d2"] for r in trunc], [r["d2"] for r in trunc], s=22, alpha=0.7, c="#7c3aed")
        mx = max(12.0, max(r["d2"] for r in trunc))
        ax.plot([0, mx], [0, mx], "k--", lw=1.1, label="No change (y=x)")
        ax.set_xlabel(r"Full Trajectory $\hat{D}_2$ (includes loop)"); ax.set_ylabel(r"Pre-Loop Truncated $\hat{D}_2$")
        ax.set_title(f"D. Loop Collapse Artifact: Truncating Before Loop Onset (n={len(trunc)})")
        ax.legend(fontsize=8); ax.grid(alpha=0.25)

    fig.suptitle("Cross-Model, Control & Mode Synthesis of Correlation Dimension (D2)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out_dir, "fig5_cross_mode_synthesis.png"), dpi=160)
    return {"n_single": len(single), "n_lr_pairs": len(lr_rows), "n_trunc": len(trunc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-root", default=os.path.join(REPO_ROOT, "results", "d2_suite"))
    ap.add_argument("--extracted-root", default=os.path.join(REPO_ROOT, "results", "rp_extracted"))
    ap.add_argument("--skip-synthesis", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.join(args.suite_root, "00_methodology")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()

    summary: Dict[str, Any] = {}
    print("[d2_methodology] Running N-convergence study...", flush=True)
    summary.update(study_n_convergence(args.extracted_root, out_dir))
    print("[d2_methodology] Running pooling experiment...", flush=True)
    summary.update(study_pooling_experiments(args.extracted_root, out_dir, os.path.join(args.suite_root, "04_creative_comparisons", "pooling_experiments")))
    print("[d2_methodology] Running Theiler, surrogate, and layer-depth studies...", flush=True)
    summary.update(study_theiler_surrogates_and_layers(args.extracted_root, out_dir, os.path.join(args.suite_root, "04_creative_comparisons", "layer_by_layer_profile")))
    if not args.skip_synthesis:
        print("[d2_methodology] Running cross-mode synthesis...", flush=True)
        summary["synthesis"] = study_cross_mode_synthesis(args.suite_root, out_dir)

    with open(os.path.join(out_dir, "methodology_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[d2_methodology] DONE in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
