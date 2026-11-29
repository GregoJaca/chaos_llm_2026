# Copying the finished recurrence-plot suite

## From x11 (recommended — complete archive, 302 MB, 2,391 PNGs)

On your own machine:

```bash
scp x11:/u0/grego/LLM/recurrence_plots_final.tar.gz ~/recurrence_plots_final.tar.gz
tar -xzf ~/recurrence_plots_final.tar.gz
cd rp_final
```

Archive MD5: `5f09b4b25b18a78654ec3bb2b5ea8829`

## From dad (your laptop, same archive)

```bash
scp dad:C:/Users/hjaca/research/chaos_llm_2026/results/recurrence_plots_final.tar.gz ~/recurrence_plots_final.tar.gz
tar -xzf ~/recurrence_plots_final.tar.gz
```

## Where things are after extraction

- `README.md` — folder guide (start here)
- `00_methodology/README.md` — plain-language answer to the reviewer's parameter question;
  `fig1`–`fig5` plus `methodology_summary.json` / `methodology_metrics.csv`
- `01_first_layer/`, `02_last_layer/` — single RPs, separated by layer
- `03_truncated_pre_loop/` — pre-loop truncation
- `04_creative_comparisons/` — loop vs replay diffs/CRP/JRP/distance-difference,
  perturbed vs unperturbed, first vs last, fan, continuous maps, CRN vs IND
- `05_remarkable_curated/` — ~68 selected "remarkable" plots (copies; originals kept)
- `06_data_for_pdf/` — catalog + bit-packed RP cache for vector PDF export later
