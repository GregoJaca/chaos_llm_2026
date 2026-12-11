# Simple loop-ratio fits (phase 2, `T=1`, last saved layer)

Quantity: \(L(t)=\log(a_{\rm closed}/a_{\rm replay})\), median over directions.
One representative prompt per model. \(R^2\) is in log space. Fits have two
parameters except the three genuinely sigmoidal curves (`DeepSeek-14B`,
`Qwen3-14B`, `Phi-4`), which use the three-parameter Hill form.

## Figures

- `pack_loop_ratio_per_model_linlog.pdf` — raw medians, \(R^2\) bottom-right.
- `pack_loop_ratio_per_model_linlog_smooth3.pdf` — 3-point moving average
  (endpoints preserved), same forms refit to the smoothed median.
- `pack_loop_ratio_per_model_linlog_savgol.pdf` — 5-point quadratic
  Savitzky–Golay, same forms refit.
- `pack_loop_loglog_ds15.pdf`, `pack_loop_loglog_randqwen.pdf` — 3000-token
  runs; panel (b) legend enlarged.
- `pack_loop_loglog_ds15_randqwen.pdf` — stacked combined figure; shared top
  legend, no \(t\) label on the top row.
- `pack_loop_ratio_universal_exp.pdf` — one 2-parameter law for all 12 models
  (recommended single law).
- `pack_loop_ratio_universal_hyperbolic.pdf` and
  `pack_loop_ratio_universal_powsat.pdf` — the two runner-up single laws.

## Per-model fits

Numbers and parameters: `fit_table_simple.md`, `.tex`, `.csv`.

Light smoothing helps the median curves. Mean per-model \(R^2\) over the 12
models: raw \(0.864\), 3-point moving average \(0.915\), Savitzky–Golay
\(0.897\). The moving average with preserved endpoints is the better simple
choice; Savitzky–Golay is the standard alternative and is slightly worse here.

## One law for everything

The same 2-parameter exponential saturation is fitted to every model,

\[
L(t)=A\left(1-e^{-t/\tau}\right).
\]

On the 3-point smoothed medians: mean \(R^2=0.848\) over all 12 models
(median \(0.844\), worst \(0.758\)); excluding the four noisy curves
(`Qwen2.5-3B`, `Qwen3.5-9B`, `Mamba-130m`, `Pythia-410m`), mean
\(R^2=0.866\), median \(0.867\). This is the best aggregate 2-parameter law.

The runner-up is the hyperbolic saturation
\(L=A(t-1)/(\tau+t-1)\): mean \(0.845\), median \(0.830\) (clean: \(0.847\),
\(0.803\)). It is statistically tied overall but fits `DeepSeek-1.5B` much
better (\(0.950\) vs \(0.823\)). The saturating power law
\(A(1-t^{-\beta})\) is the best special case for `DeepSeek-1.5B` (\(0.968\))
but is poor on the sigmoidal 14B curves (mean \(0.695\) overall).

Use `fit_table_universal.md` / `.tex` / `.csv`. If the paper needs a single
formula everywhere, use the exponential figure and the first universal table;
if `DeepSeek-1.5B` must remain the showcase, the hyperbolic figure is the
better compromise.

## Long-horizon fits (3000 tokens, 32 directions)

- `DeepSeek-1.5B`: \(L=A(1-t^{-\beta})\) with \(A=6.01\) nats,
  \(\beta=0.304\), \(R^2=0.77\) over 375 saved points. Replaces the old
  exponential fit (\(A=5.3\), \(\tau=29\), \(R^2=0.60\)).
- `randQwen`: \(L=A(1-e^{-t/\tau})\) with \(A=3.22\) nats,
  \(\tau=1141\), \(R^2=0.99\).

Suggested caption change for the DeepSeek figure: replace
\(\exp[L_\infty(1-e^{-t/\tau})]\) (\(L_\infty=5.3\), \(\tau=29\),
\(R^2=0.60\)) by \(\exp[A(1-t^{-\beta})]\) (\(A=6.0\) nats,
\(\beta=0.30\), \(R^2=0.77\)).

## Files

All PDFs and tables are in `analysis_loop_fit/out/`. The scripts are in
`analysis_loop_fit/simple/` (`make_simple.py`, `make_universal.py`,
`smoothing.py`); `python analysis_loop_fit/simple/make_simple.py` and
`python analysis_loop_fit/simple/make_universal.py` reproduce the figures and
tables.
