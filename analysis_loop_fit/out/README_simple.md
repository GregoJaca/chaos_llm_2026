# Exponential loop/replay fits (`T=1`, last saved layer)

Fitted quantity:

\[
L(t)=\ln\frac{a_{\rm closed}(t)}{a_{\rm replay}(t)},\qquad
L(t)=L_\infty\left(1-e^{-t/\tau}\right).
\]

Four PDFs, all with the same two-parameter law:

- `pack_loop_ratio_universal_exp.pdf` — raw medians, fit to the raw median.
- `pack_loop_ratio_universal_exp_smooth3.pdf` — endpoint-preserving
  3-point moving average, fit to the smoothed median. This is the polished
  version that matches the earlier approved look.
- `pack_loop_loglog_ds15_randqwen.pdf` — 3000-token long-horizon runs, raw.
- `pack_loop_loglog_ds15_randqwen_smooth3.pdf` — same, ratio curve smoothed
  with the 3-point moving average before the fit. Panel (a) is unchanged.

Parameters and \(R^2\): `fit_table_exp.{md,tex,csv}`. The universal grid uses
one representative prompt per model; `DeepSeek-1.5B` and `randQwen` use
prompt 1, the same orbit as the long-horizon figure. All other prompts are
unchanged.

## Fit quality

Universal grid (1600 tokens, 64 directions):

- 3-point MA: mean \(R^2=0.852\), median \(0.867\), worst \(0.758\);
  eight non-noisy models: mean \(0.872\), median \(0.873\).
- Raw: mean \(R^2=0.784\).
- `DeepSeek-1.5B` (prompt 1): \(L_\infty=5.41\), \(\tau=28.9\),
  \(R^2=0.763\) raw; \(L_\infty=5.41\), \(\tau=30.6\), \(R^2=0.874\) MA3.
- `randQwen` (prompt 1): \(L_\infty=2.74\), \(\tau=824\),
  \(R^2=0.996\).

Long-horizon (3000 tokens, prompt 1, 32 matched directions):

- `DeepSeek-1.5B`: raw \(L_\infty=5.30\), \(\tau=29.1\), \(R^2=0.600\);
  MA3 \(L_\infty=5.30\), \(\tau=31.4\), \(R^2=0.768\).
- `randQwen`: raw \(L_\infty=3.22\), \(\tau=1141\), \(R^2=0.992\);
  MA3 essentially identical (\(R^2=0.992\)).

## Why the old DeepSeek-1.5B panels looked different

They used different data, not different arithmetic:

- The old universal panel used **prompt 3**, the 1600-token phase-2 run
  (64 directions), and plotted the **3-point moving average**.
- The combined long-horizon panel used **prompt 1**, the 3000-token
  `L3000` run (32 matched directions), and plotted the **raw** median.

Prompt 3 has a much higher and faster ratio (about 560 at \(t=1593\) versus
205 for prompt 1), so the curves genuinely differed. Both figures now use
prompt 1 and the exponential law. On the overlap the medians agree closely
(205 versus 206 at \(t=1593\)); the remaining mid-range difference is
direction sampling (64 versus 32 directions) and the different run lengths.
The MA3 fits are also consistent: \(L_\infty=5.41,\tau=30.6\) (universal)
versus \(5.30,31.4\) (long horizon).

One data inconsistency was also fixed in panel (a): the closed-loop median
previously used all 64 loop directions while replay used only the 32
directions that have matched replay pairs. Panel (a) now uses the same 32
matched directions for both curves.

## Caption for the combined figure

Use this with `pack_loop_loglog_ds15_randqwen.pdf` (raw):

```latex
\caption{Closed loop vs.\ network-only replay at $T=1$ for
\texttt{DeepSeek-1.5B} and \texttt{randQwen}. (a) Normalized response
$\|\delta h_L(t)\|/\|\delta h_L(1)\|$ (median and IQR band).
(b) Feedback ratio $a_{\mathrm{closed}}(t)/a_{\mathrm{replay}}(t)$ with the
exponential saturation fit $\exp[L_\infty(1-e^{-t/\tau})]$
(DeepSeek-1.5B: $L_\infty = 5.3$ nats, $\tau = 29$ steps, $R^2 = 0.60$)
(randQwen: $L_\infty = 3.2$ nats, $\tau = 1141$ steps, $R^2 = 0.99$).}
```

For `pack_loop_loglog_ds15_randqwen_smooth3.pdf`, change the DeepSeek-1.5B
numbers to \(L_\infty=5.3\) nats, \(\tau=31\) steps, \(R^2=0.77\), and add
``3-point moving average of the median ratio'' before the fit parameters.
The randQwen numbers are unchanged. The raw DeepSeek numbers are the same as
in the old caption because the old caption already described the exponential;
the retired saturating power-law fit (\(A=6.0\), \(\beta=0.30\)) is gone.

## Reproduce

```bash
python analysis_loop_fit/simple/make_final.py
```
