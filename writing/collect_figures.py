"""Collect all figures needed for writing/new_findings.tex and companion choices into writing/final_figures/.

To add more figures later, append their paths or filenames to FIGURES below
and re-run:
    python writing/collect_figures.py
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "final_figures")

# Ordered search roots (first match wins, so freshly generated update_figures/ takes priority)
SEARCH_DIRS = [
    os.path.join(REPO, "update_figures"),
    os.path.join(REPO, "notebook", "update_figures"),
    os.path.join(REPO, "notebook", "figures"),
]

# List every figure to copy into writing/final_figures/.
# Entries may be relative paths from repo root (e.g. "update_figures/foo.png")
# or plain filenames (e.g. "foo.png"), which are searched across SEARCH_DIRS.
FIGURES = [
    "update_figures/pack_rotation_controls.png",
    "update_figures/pack_time_layers_controls.png",
    "update_figures/pack_loop_loglog_ds15.png",
    "update_figures/pack_loop_feedback.png",
    "update_figures/pack_loop_sampling_modes.png",
    "update_figures/pack_loop_sampling_modes_t600.png",
    "update_figures/pack_loop_sampling_modes_t600_loglog.png",
    "update_figures/pack_loop_ratio_per_model_linlin.png",
    "update_figures/pack_loop_ratio_per_model_linlog.png",
    "update_figures/pack_loop_ratio_all_linlin.png",
    "update_figures/pack_loop_ratio_all_linlog.png",
    "update_figures/pack_loop_metric_T.png",
    "update_figures/pack_loop_fsle.png",
    "update_figures/pack_loop_finitetime.png",
    "update_figures/pack_gate_law_loglog.png",
    "update_figures/pack_gate_law_per_model.png",
    "update_figures/pack_loop_selfreg.png",
    "update_figures/pack_loop_selfreg_big.png",
    "update_figures/pack_loop_metric_M.png",
    "update_figures/pack_depth_relative_grid.png",
    "update_figures/pack_gate_linlog_per_model.png",
    "update_figures/pack_time_all_models.png",
    "update_figures/fig_entropy.png",
    "update_figures/fig_entropy_all_grid.png",
    "update_figures/fig_entropy_ecdf_all.png",
    "update_figures/pack_window_exact.png",
    "update_figures/pack_window_exact_models.png",
    "update_figures/long_horizon_4k_deepseek.png",
    "update_figures/long_horizon_tf_grid.png",
    "update_figures/long_horizon_loop_grid.png",
    "update_figures/long_horizon_replay_grid.png",
    "update_figures/long_horizon_ind_grid.png",
    "update_figures/long_horizon_divergence_ecdf.png",
    "update_figures/long_horizon_mode_summary.png",
    "update_figures/long_horizon_onset_concentration.png",
    "update_figures/long_horizon_ds15.png",
    "update_figures/long_horizon_qwen25.png",
    "update_figures/long_horizon_qwen34.png",
    "update_figures/long_horizon_qwen35.png",
    "update_figures/long_horizon_phi.png",
    "update_figures/long_horizon_ds14.png",
    "update_figures/long_horizon_qwen314.png",
    "update_figures/long_horizon_qwen35_9b.png",
    "update_figures/long_horizon_phi4.png",
    "update_figures/long_horizon_mamba.png",
    "update_figures/long_horizon_pythia.png",
    "update_figures/long_horizon_randqwen.png",
    "update_figures/long_horizon_ar_ds15.png",
    "update_figures/long_horizon_ar_qwen25.png",
    "update_figures/long_horizon_ar_qwen34.png",
    "update_figures/long_horizon_ar_qwen35.png",
    "update_figures/long_horizon_ar_phi.png",
    "update_figures/long_horizon_ar_ds14.png",
    "update_figures/long_horizon_ar_qwen314.png",
    "update_figures/long_horizon_ar_qwen35_9b.png",
    "update_figures/long_horizon_ar_phi4.png",
    "update_figures/long_horizon_ar_mamba.png",
    "update_figures/long_horizon_ar_pythia.png",
    "update_figures/long_horizon_ar_randqwen.png",
]


def resolve(entry):
    # 1. Exact relative path from repo root
    direct = os.path.join(REPO, entry)
    if os.path.isfile(direct):
        return direct
    # 2. Search by basename across SEARCH_DIRS
    name = os.path.basename(entry)
    for d in SEARCH_DIRS:
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return cand
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    items = list(FIGURES) + sys.argv[1:]
    missing = []
    copied = 0
    for entry in items:
        src = resolve(entry)
        if src is None:
            missing.append(entry)
            continue
        dst = os.path.join(OUT_DIR, os.path.basename(src))
        shutil.copy2(src, dst)
        copied += 1
        print(f"copied {os.path.relpath(src, REPO)} -> final_figures/{os.path.basename(dst)}")
    if missing:
        print("MISSING:", missing, file=sys.stderr)
        sys.exit(1)
    print(f"done: {copied} figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
