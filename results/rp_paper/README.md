# Recurrence analysis for the paper (RR = 0.03)

This folder contains the quantitative recurrence analysis used in
`writing/Chaos_in_LLM/main.tex` (subsec. Recurrence Plots).

## Files

- `rqa_layer0_last_rr003.csv` — the paper table: layer 0 and last layer for
  674 trajectories, DET/LAM/TT at RR = 0.03.
- `rqa_all_rr003.csv` — older layer-1 vs last-layer table (kept for reference).
- `selected_rqa.csv` — RQA for the four candidate first/last pairs shown in
  the paper figure/table.
- `table_layer_pooled.csv`, `table_layer_by_mode.csv`,
  `table_layer_by_model.csv` — intermediate summaries.

## Parameters

- Distance: cosine, `1 - cos(x, y)`.
- Threshold: quantile chosen to give a fixed recurrence rate RR = 0.03.
- Theiler window: 1 (main diagonal and immediate neighbours excluded).
- RQA: DET, LAM, TT from `src/chaos_llm/rp/metrics.py`.

RR = 0.03 was chosen because it lies in the stable, readable band
0.02–0.10. At a fixed absolute distance the recurrence rate varies by more
than a factor of two between layers; at RR = 0.30 the repetition examples
saturate (DET ≈ 1, TT > 40) and the plots become almost solid black.
See `writing/Chaos_in_LLM/figures_pdf/RP/paper_selected/README.txt`.

## Scripts

- `scripts/rp_broad_rqa.py` — compute the full RR = 0.03 table (run on x11).
- `scripts/rp_aggregate_tables.py` — pooled/by-mode/by-model summaries.
- `scripts/rp_paper_figures.py` — individual selected panels + selected RQA.
- `scripts/rp_paper_combined.py` — the two combined paper figures.
- `scripts/rp_make_tables.py` - the six main LaTeX tables and the optional
  per-model appendix table.

## Key numbers

- Pooled over 674 trajectories: DET 0.600 → 0.640 (+6.7%, 62% up,
  Wilcoxon p = 2.5e-14).
- Autoregressive, trained Transformers (n = 88), layer 0 to last: DET
  0.340 → 0.517 (+52.0%, 92% up, p = 3.3e-13).
- Autoregressive controls, layer 0 to last: Mamba +17.4% (n = 19), randQwen
  +110.8% (n = 13); the sign of the LAM change differs (Mamba -33.1%,
  randQwen +116.2%).
- Within trained Transformers DET increases in all modes: AR +52.0%,
  teacher-forced +29.6%, closed loop +37.4%, replay +41.2%.
- PECs and independent sampling are AR variants and are merged into AR;
  CRN is a sampling control and is excluded from these tables.
