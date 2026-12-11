# Recurrence analysis for the paper (RR = 0.03)

This folder contains the quantitative recurrence analysis used in
`writing/Chaos_in_LLM/main.tex` (subsec. Recurrence Plots).

## Files

- `rqa_all_rr003.csv` — one row per (trajectory, layer): DET, LAM, TT, mean
  diagonal length, entropy, N, epsilon. 674 paired trajectories (1,348 rows)
  from `x11:/u0/grego/LLM/rp_extracted`.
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
- Autoregressive, trained Transformers (n = 88): DET 0.410 → 0.517
  (+26.2%, 80% up, p = 1.5e-10).
- Autoregressive controls: Mamba −4.1% (n = 19, n.s.), randQwen −28.0%
  (n = 13), Pythia-410M step 0 +0.8% (n = 6, n.s.).
- Within trained Transformers the layer increase persists across AR,
  teacher-forced, closed-loop and replay modes (+10% to +26%).
- PECs and independent sampling are AR variants and are merged into AR;
  CRN is a sampling control and is excluded from these tables.
