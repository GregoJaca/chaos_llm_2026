# Copying the Finished Correlation Dimension ($D_2$) Suite

## Archive Details

- **Contents:** **2,600 cataloged plots** (**2,689 PNGs** total including methodology figures and 72 curated copies) across all models (`DeepSeek-1.5B`, `Qwen2.5-3B`, `Qwen3-4B`, `Qwen3.5-2B`, `Phi-4-mini`), 9B–14B models (`DeepSeek-14B`, `Phi-4-14B`, `Qwen3-14B`, `Qwen3.5-9B`), controls (`Mamba-130M/370M/790M`, `Pythia-410M`, `Pythia-410M step0`, `randQwen`), and synthetic benchmarks (`Henon`, `Lorenz`, `3-Torus`, `10D/50D Gaussian`, `50D Random Walk`).
- **Archive size:** **61 MB** (well below 100 MB)
- **MD5:** `145e71cd626b83048ebe3ad925a2eaf2`

## From `x11`

```bash
scp x11:/u0/grego/LLM/correlation_dimension_final.tar.gz ~/correlation_dimension_final.tar.gz
tar -xzf ~/correlation_dimension_final.tar.gz
cd d2_final
```

## From `dad` (this machine)

```bash
scp dad:C:/Users/hjaca/research/chaos_llm_2026/results/correlation_dimension_final.tar.gz ~/correlation_dimension_final.tar.gz
tar -xzf ~/correlation_dimension_final.tar.gz
cd d2_final
```

## Folder Guide

- `README.md` — overview, plot reading guide, summary table
- `00_methodology/` — plain-language `README.md` answering the reviewer's convergence comment and the trajectory-pooling question, plus diagnostic figures (`fig1`–`fig5`, `fig4b`) and `methodology_summary.json`
- `01_first_layer/` & `02_last_layer/` — standalone single-PNG $D_2$ plots split by layer, generation mode (`ar_free_run`, `ar_pecs`, `teacher_forced`, `soft_loop`, `replay`, `sampling_crn_ind`), `spark_big_models/`, `long_5000/`, and `controls/`
- `03_truncated_pre_loop/` — pre-loop truncated $D_2$ plots for loop-collapsing trajectories
- `04_creative_comparisons/` — `loop_vs_replay/`, `generation_modes_matched/`, `first_vs_last_layer/`, `layer_by_layer_profile/`, `perturbed_vs_unperturbed/`, `tangent_residual_d2/`, `crn_vs_ind/`, `euclidean_vs_cosine/`, `pooling_experiments/`, `synthetic_controls/`
- `05_remarkable_curated/` — 72 curated copies spanning all phenomena (originals kept in place)
- `06_data_for_pdf/` — `d2_catalog.csv`, `d2_catalog.json`, and `d2_curves_cache.npz` for instant vector PDF re-export via `scripts/d2_reexport_pdf.py`
