# Paper figure tasks — exhaustive checklist (author requests, 2026-12-10)

Reference for font/panel sizes: `figures/pack_loop_loglog_ds15.pdf` (perfect as is,
except the `$t$` label change below). `figures/pack_loop_selfreg.pdf` is fine as is
(same `$t$` exception). Recurrence plots (`figures_pdf/RP/`) are never touched.
Legacy thesis raster wraps (`mlp_jacobian_layers`, `mlp_mft_comparison`,
`attn_jacobian_layers`, `perturb_scaling_r`, `mft_assumption1_diag`,
`mft_assumption2_cv`) have no raw data in this repo and cannot be restyled; left as is.

## Every figure used in `writing/Chaos_in_LLM/main.tex` (non-RP, non-legacy)

- [x] `pack_depth_relative_grid.pdf` — larger fonts; add Qwen3.5-9B depth data (now 12 models)
- [x] `long_horizon_ar_ds15.pdf`, `long_horizon_ar_randqwen.pdf` — larger fonts, no overlaps
- [x] `pack_loop_loglog_ds15.pdf` — reference; only `step $t$` → `$t$`
- [x] `pack_loop_metric_M.pdf` — larger fonts
- [x] `pack_loop_selfreg.pdf` — fine as is; only `step $t$` → `$t$`
- [x] `pack_loop_sampling_modes_t600_loglog.pdf` — larger fonts, decade ticks only
- [x] `pack_loop_ratio_per_model_linlog.pdf` — larger fonts, decade ticks only
- [x] `pack_loop_metric_T.pdf` → replaced by `pack_loop_metric_T_all12_pct.pdf` (12 models, IQR bars)
- [x] `pack_loop_fsle.pdf` → replaced by `pack_loop_fsle_all12_pct.pdf` (12 models, IQR bands)
- [x] `pack_loop_finitetime.pdf` → replaced by `pack_loop_finitetime_all12_pct.pdf`;
      also: less empty space, panels larger/closer, axis text closer to panels
- [x] `pack_loop_selfreg_big.pdf` — fine as is; only `step $t$` → `$t$`
- [x] `long_horizon_ind_grid.pdf`, `long_horizon_tf_grid.pdf`,
      `long_horizon_loop_grid.pdf`, `long_horizon_replay_grid.pdf` — larger fonts
- [x] `long_horizon_4k_deepseek.pdf` — larger fonts
- [x] `pack_time_all_models.pdf` — REMOVED from paper (see deprecated list)
- [x] `pack_rotation_controls.pdf` (not in main.tex) — wire new rotation-angle files when present

Rules for all of the above: frameless legends; consistent model/mode colors and
canonical model order; log axes show powers of ten only ($10^0, 10^1, \dots$),
2–4 y-ticks per panel in multi-panel figures; no text overlaps; no excess whitespace.

## Label replacement (all builders)

- [x] Every `generated token $t$`, `generated step $t$`, `step $t$`,
      `first divergence step $t$` in figure code → `$t$`
      (`analysis_update/build_paper_figures.py`, `analysis_phase2/build_paper_pdfs.py`,
      `analysis_phase2/paper_figs.py`)

## Stop generating + delete from `writing/Chaos_in_LLM/figures/`

- [x] `pack_time_layers_controls_all12.pdf`
- [x] `pack_time_all_models_all12.pdf`
- [x] `pack_time_all_models.pdf` (also remove its figure block from `main.tex`)
- [x] `long_horizon_mode_summary.pdf`
- [x] `long_horizon_onset_concentration.pdf`
- [x] `long_horizon_divergence_ecdf.pdf`
- [x] `pack_loop_ratio_per_model_linlin.pdf`
- [x] Superseded percentile/metric files (one PDF per metric at the end):
      `pack_loop_finitetime_pct.pdf`, `pack_loop_fsle_pct.pdf`, `pack_loop_metric_T_pct.pdf`,
      `pack_loop_finitetime.pdf`, `pack_loop_fsle.pdf`, `pack_loop_metric_T.pdf`,
      `pack_loop_finitetime_all12.pdf`, `pack_loop_fsle_all12.pdf`, and the duplicate
      `pack_loop_sampling_modes_all12.pdf` (identical to the `t600` file)

## New 4-model self-regulation variants (author will choose one)

Models (canonical order): DeepSeek-1.5B, Qwen3.5-9B, Mamba-130m, randQwen.
Same log-log style as `pack_loop_selfreg.pdf`, each panel taller than in the 8-model stack.

- [x] `pack_loop_selfreg_4models_rows.pdf` — 4 rows × 1 column, tall panels
- [x] `pack_loop_selfreg_4models_2x2.pdf` — 2 × 2, tall panels

## New data from the GPU campaigns (all under `results/phase2`, summaries in `results/phase2_summary/`)

Local check 2026-12-10: x11 unreachable (`scp` connection closed), so figures use the
local summaries (1709 entries). The builders pool from the summaries, so queued runs
appear automatically after the next summary pull. Still missing locally:

- CRN for Phi-4-mini, Pythia-410m (queued on x11) — `pack_loop_metric_M` CRN bars empty until then
- T-sweep (T = 0.35, 0.5, 2.0) for Qwen3-4B, Qwen3.5-2B, Phi-4-mini, Pythia-410m (queued on x11)
  — those panels in `pack_loop_metric_T_all12_pct` show only the T = 1 point until then

Present locally and to be wired in:

- [x] Rotation angles: `results/nonnorm/qwen35_9b_w4096/nonnorm.npz` present;
      `results/nonnorm/<tag>_w4096/` for qwen25, qwen34, qwen35, phi, mamba, pythia
      guarded by existence (x11 queue). Add to `build_rotation_controls`
      and `analysis_update/pack_rotation_controls.py`.
- [x] Depth: `results_big_small/big_Qwen3_5_9B_inter.npz` present (128 dirs, 32 layers).
      Add `"Qwen3.5-9B": ("results_big_small/big_Qwen3_5_9B", 32)` to `cache.BIG`;
      include Qwen3.5-9B in the depth-relative grid.
- [x] CRN / T-sweep / matched closed-loop replay / 3000-token horizons: already pooled
      from `results/phase2_summary/{x11,spark}.npz` by `analysis_phase2/build_paper_pdfs.py`;
      regenerate `final_figures*/long_horizon_table.tex` from the summaries.
- [x] Data corrections already in the summaries: cross-campaign pooling fix;
      matched replay feeds the closed-loop orbit; ratio curves start at t = 1.

## Verification

- [x] Rebuild: `python analysis_update/build_paper_figures.py` then
      `python analysis_phase2/build_paper_pdfs.py`
- [x] Visually inspect every used figure in `_tmp/fig_preview/` (sizes vs the loglog
      reference, no overlaps, no blank/overcrowded axes, `$t$` labels only)
- [x] Compile `main.tex`: blocked before figures load by a pre-existing environment issue
      (`aps4-1.rtx` not found in the local MiKTeX; class files unchanged by this work).
      All 35 `\includegraphics` paths verified to exist on disk instead.
- [x] Commit per builder/file group (`figures/*.pdf` are gitignored)
