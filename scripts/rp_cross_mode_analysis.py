"""Cross-model, control, mode, and pre-loop statistical summary over the unified RP catalog."""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import collections
import csv
import json
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _agg_stats(rows: list[dict], metric_keys=("det", "lam", "tt", "l_mean", "entr_norm", "eps")) -> dict:
    out: dict = {"n": len(rows)}
    for k in metric_keys:
        vals = [float(r[k]) for r in rows if r.get(k) not in ("", None) and np.isfinite(float(r[k]))]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "median": float(np.median(arr)),
                "q25": float(np.quantile(arr, 0.25)),
                "q75": float(np.quantile(arr, 0.75)),
            }
    return out


def analyze_catalog(suite_root: str) -> dict:
    cat_path = os.path.join(suite_root, "06_data_for_pdf", "rp_catalog.json")
    cat = json.load(open(cat_path, encoding="utf-8"))
    recs = cat["records"]

    single = [r for r in recs if r["category"] == "single_rp" and r["layer"] in ("first", "last")]

    # Group by (model, layer) for AR/free-run and across all modes
    by_model_layer: dict = {}
    grp = collections.defaultdict(list)
    for r in single:
        grp[(r["model"], r["layer"])].append(r)
    for (m, l), rows in sorted(grp.items()):
        by_model_layer[f"{m}__{l}"] = _agg_stats(rows)

    # Group by generation mode category (AR vs TF vs Soft-Loop vs Replay vs CRN vs Ind)
    def _mode_family(r: dict) -> str:
        if r["is_control"]:
            return f"ctrl_{r['mode']}"
        m = r["mode"]
        if m in ("ar_greedy", "ar_pecs", "free_run_ar", "ar_window"):
            return "trained_AR"
        if m == "teacher_forced":
            return "trained_TF"
        if m in ("soft_loop", "loop"):
            return "trained_SoftLoop"
        if m == "replay":
            return "trained_Replay"
        if m in ("crn", "ind"):
            return f"trained_{m.upper()}"
        return m

    by_mode: dict = {}
    grp_m = collections.defaultdict(list)
    for r in single:
        grp_m[(_mode_family(r), r["layer"])].append(r)
    for (mf, l), rows in sorted(grp_m.items()):
        by_mode[f"{mf}__{l}"] = _agg_stats(rows)

    # Pre-loop truncation paired comparison (full vs cut)
    trunc_rows = [r for r in recs if r["category"] == "truncated_pre_loop"]
    single_by_pid = {r["plot_id"]: r for r in single}
    trunc_pairs = []
    for tr in trunc_rows:
        orig_pid = tr["plot_id"].replace("trunc__", "", 1)
        if orig_pid in single_by_pid:
            fr = single_by_pid[orig_pid]
            trunc_pairs.append({
                "model": tr["model"],
                "layer": tr["layer"],
                "mode": tr["mode"],
                "prompt": tr["prompt"],
                "full_N": int(fr["N"]),
                "cut_N": int(tr["N"]),
                "full_det": float(fr["det"]),
                "cut_det": float(tr["det"]),
                "delta_det": float(tr["det"]) - float(fr["det"]),
                "full_lam": float(fr["lam"]),
                "cut_lam": float(tr["lam"]),
            })

    # Comparison categories summary (Jaccard, dist_corr, crp_sync)
    comp_cats = ("loop_vs_replay_diff", "perturbed_vs_unperturbed", "crn_vs_ind", "first_vs_last_diff")
    comp_summary: dict = {}
    grp_cmp = collections.defaultdict(list)
    for r in recs:
        if r["category"] in comp_cats:
            grp_cmp[(r["category"], r["mode"], r["layer"], "ctrl" if r["is_control"] else "trained")].append(r)
    for (cat_k, mk, lk, tk), rows in sorted(grp_cmp.items()):
        comp_summary[f"{cat_k}__{mk}__{tk}__{lk}"] = _agg_stats(rows, metric_keys=("jaccard", "dist_corr", "crp_sync", "det", "lam"))

    summary = {
        "n_catalog_records": len(recs),
        "n_single_first_last": len(single),
        "n_curated": int(cat.get("n_curated", 0)),
        "counts_by_category": dict(collections.Counter(r["category"] for r in recs)),
        "counts_by_model": dict(collections.Counter(r["model"] for r in recs)),
        "counts_by_layer": dict(collections.Counter(r["layer"] for r in recs)),
        "by_model_layer": by_model_layer,
        "by_mode_family_layer": by_mode,
        "creative_comparisons": comp_summary,
        "truncated_pre_loop_pairs": {
            "n_pairs": len(trunc_pairs),
            "full_det_mean": float(np.mean([p["full_det"] for p in trunc_pairs])) if trunc_pairs else 0.0,
            "cut_det_mean": float(np.mean([p["cut_det"] for p in trunc_pairs])) if trunc_pairs else 0.0,
            "delta_det_mean": float(np.mean([p["delta_det"] for p in trunc_pairs])) if trunc_pairs else 0.0,
            "full_lam_mean": float(np.mean([p["full_lam"] for p in trunc_pairs])) if trunc_pairs else 0.0,
            "cut_lam_mean": float(np.mean([p["cut_lam"] for p in trunc_pairs])) if trunc_pairs else 0.0,
        },
    }

    out_dir = os.path.join(suite_root, "00_methodology")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cross_mode_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(out_dir, "cross_mode_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_type", "group_key", "n", "det_mean", "det_std", "lam_mean", "tt_mean", "l_mean", "entr_norm", "eps_mean"])
        for gtype, gdict in [("model_layer", by_model_layer), ("mode_layer", by_mode)]:
            for gk, st in sorted(gdict.items()):
                w.writerow([
                    gtype, gk, st["n"],
                    round(st.get("det", {}).get("mean", 0.0), 4),
                    round(st.get("det", {}).get("std", 0.0), 4),
                    round(st.get("lam", {}).get("mean", 0.0), 4),
                    round(st.get("tt", {}).get("mean", 0.0), 3),
                    round(st.get("l_mean", {}).get("mean", 0.0), 3),
                    round(st.get("entr_norm", {}).get("mean", 0.0), 4),
                    round(st.get("eps", {}).get("mean", 0.0), 4),
                ])

    # Render Figure 6: Cross-Architecture, Controls, Modes, and Truncation Effect
    fig = Figure(figsize=(13.2, 8.2), dpi=190, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # Panel A: Determinism across generation modes (Layer 1 vs Layer Last)
    ax = axes[0, 0]
    mode_order = [
        ("trained_AR", "AR Free-Run"),
        ("trained_TF", "Teacher-Forced"),
        ("trained_SoftLoop", "Soft-Loop"),
        ("trained_Replay", "Replay"),
        ("trained_CRN", "CRN"),
        ("trained_IND", "Ind Sampling"),
    ]
    avail_modes = [(k, lbl) for k, lbl in mode_order if f"{k}__last" in by_mode or f"{k}__first" in by_mode]
    x = np.arange(len(avail_modes))
    det_f = [by_mode.get(f"{k}__first", {}).get("det", {}).get("mean", 0.0) for k, _ in avail_modes]
    det_l = [by_mode.get(f"{k}__last", {}).get("det", {}).get("mean", 0.0) for k, _ in avail_modes]
    ax.bar(x - 0.18, det_f, width=0.35, color="#3b82f6", label="First Block (Layer 1)")
    ax.bar(x + 0.18, det_l, width=0.35, color="#0f766e", label="Final Block (Layer L)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in avail_modes], rotation=20, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Determinism (DET)")
    ax.set_title("A. Trained LLMs: DET by Generation Mode & Layer")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    # Panel B: Trained LLMs vs Controls (AR greedy/free-run, Layer Last)
    ax = axes[0, 1]
    ar_rows = [r for r in single if r["layer"] == "last" and r["mode"] in ("ar_greedy", "free_run_ar", "ar_pecs")]
    ar_by_m = collections.defaultdict(list)
    for r in ar_rows:
        ar_by_m[r["model"]].append(float(r["det"]))
    pref_models = [
        "ds15", "qwen25", "qwen34", "qwen35", "phi",
        "DeepSeek-14B", "Qwen3-14B", "Phi-4-14B", "Qwen3.5-9B",
        "mamba130", "mamba370", "mamba790", "pythia410", "pythia410_step0", "randqwen_g1.0",
    ]
    show_m = [m for m in pref_models if m in ar_by_m]
    vals_m = [float(np.mean(ar_by_m[m])) for m in show_m]
    cols_m = ["#dc2626" if (m.startswith(("mamba", "pythia", "randqwen"))) else "#1d4ed8" for m in show_m]
    x2 = np.arange(len(show_m))
    ax.bar(x2, vals_m, color=cols_m, alpha=0.88)
    ax.set_xticks(x2)
    ax.set_xticklabels(show_m, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean AR DET (Layer L)")
    ax.set_title("B. Autoregressive DET: Trained Models (blue) vs Controls (red)")
    ax.grid(alpha=0.3, axis="y")

    # Panel C: Laminarity vs Determinism landscape across all single trajectories
    ax = axes[1, 0]
    for grp_lbl, flt, col, mk in [
        ("Trained AR", lambda r: (not r["is_control"]) and r["mode"] in ("ar_greedy", "free_run_ar", "ar_pecs"), "#1d4ed8", "o"),
        ("Trained Soft-Loop/Replay", lambda r: (not r["is_control"]) and r["mode"] in ("soft_loop", "loop", "replay"), "#059669", "^"),
        ("Controls (Mamba/Pythia/Rand)", lambda r: bool(r["is_control"]), "#dc2626", "x"),
    ]:
        pts = [r for r in single if r["layer"] == "last" and flt(r)]
        if pts:
            ax.scatter([float(p["det"]) for p in pts], [float(p["lam"]) for p in pts], s=18, alpha=0.55, c=col, marker=mk, label=f"{grp_lbl} (n={len(pts)})")
    ax.set_xlabel("Determinism (DET)")
    ax.set_ylabel("Laminarity (LAM)")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("C. RQA Regime Landscape (DET vs LAM, Final Layer)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel D: Full Trajectory vs Pre-Loop Truncated DET
    ax = axes[1, 1]
    if trunc_pairs:
        ax.scatter([p["full_det"] for p in trunc_pairs], [p["cut_det"] for p in trunc_pairs], s=18, alpha=0.6, c="#7c3aed")
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="y = x (no loop inflation)")
        ax.set_xlabel("Full Trajectory DET (includes terminal loop)")
        ax.set_ylabel("Pre-Loop Truncated DET (before onset)")
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(
            f"D. Loop-Onset Truncation Effect (n={len(trunc_pairs)}): "
            f"mean DET {summary['truncated_pre_loop_pairs']['full_det_mean']:.2f} -> {summary['truncated_pre_loop_pairs']['cut_det_mean']:.2f}"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Cross-Model, Control & Trajectory-Mode RP Statistics Across Unified Suite", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out_dir, "fig6_cross_architecture_and_modes.png"), dpi=190)
    print(f"[rp_cross_mode_analysis] Saved cross_mode_summary.json & fig6 (single={len(single)}, trunc_pairs={len(trunc_pairs)})")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-root", default=os.path.join(REPO_ROOT, "results", "rp_suite"))
    args = ap.parse_args()
    analyze_catalog(args.suite_root)


if __name__ == "__main__":
    main()
