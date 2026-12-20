# Looped language models II: slow divergence, temperature control, and trained/Base dynamics

**Expanded fine-radius, long-horizon, multi-prompt, and radius × loop-count study**

Generated {{GENERATED_UTC}}. This report is the figure-first continuation of the earlier looped-model campaign. It is deliberately separate from `unified.md` / `unified.pdf` and from the first saturated looped report. Exact recipes and file-format details are in the separate [methods note](looped_expanded_methods.md).

## Executive summary

{{SUMMARY}}

The central question is not whether a looped model can diverge. It is **when divergence is slow, partial, precision-limited, prompt-dependent, or changeable without changing the architecture**. The expanded campaign was designed around those questions.

## 1. Relation to the earlier `main.tex` results

The earlier manuscript studied standard Transformers, Mamba, and a random Transformer control. Its most relevant conclusions were:

1. Greedy AR divergence is a discrete threshold crossing at low-margin tokens; teacher forcing and replay remove sustained divergence.
2. Closed-loop expected-embedding feedback amplifies perturbations, but trained models saturate when the reference logit margin becomes large relative to temperature.
3. A random control can remain in a low-margin, slowly amplifying regime.
4. Recurrence plots are descriptive: high DET or LAM can arise from simple repetition and is not standalone evidence of chaos.

The looped-model campaign **confirms the core AR/TF/replay distinction**, but adds three qualitatively new facts:

- **Recurrence depth is a control parameter.** Changing the number of loop passes \(R\) can move a model from no sustained divergence to full divergence at fixed radius, and the response is not monotonic in every model.
- **Temperature is a second stability axis.** In Ouro, lowering the soft-embedding temperature can suppress or delay sustained token divergence; raising it again can restore fast divergence. The transition is prompt-dependent.
- **Precision can hide the interesting regime.** In bfloat16, Inkling appeared to diverge quickly. In FP32, the same checkpoint has slow, partial divergence with median first flips around 630–657 steps at small radii. The pretrained Base checkpoint is much faster in LOOP than the trained checkpoint, opposite to the earlier random-Transformer control.

{{OLD_NEW_TABLE}}

## 2. Models, precision, and experimental grid

{{PROTOCOL_TABLE}}

All models use the same prompt family and perturbation construction. The main fine/ultrafine sweeps use \(T=800\), \(K=32\) on spark. The x11 companion queues use smaller \(K\) and \(T\) because of the 16 GB T4 memory limit; those settings are stated in the methods note and are not mixed silently with the spark runs.

The six tags below are used throughout the figures:

- `ouro14_fp32`: Ouro-1.4B, FP32, native \(R=4\).
- `ouro26_fp32`: Ouro-2.6B, FP32, native \(R=4\).
- `huginn_fp32`: Huginn-0125, FP32, selected \(R=4\).
- `sensenova_fp32`: SenseNova-Loop-9B, FP32, native \(R=2\).
- `inkling_fp32`: Inkling-2-Mini, FP32, native \(R=3\).
- `inkling_base_fp32`: Inkling-2-Mini-Base, FP32, native \(R=3\).

The bfloat16 matched Inkling grid is reported separately as `inkling_bf16` and `inkling_base_bf16`.

## 3. Quantities used in the figures

Let \(E\in\mathbb{R}^{P\times D}\) be the unperturbed prompt embedding matrix. For direction \(k\),

$$
U_k\sim\mathcal N(0,I_{PD}),\qquad \widetilde U_k=r\frac{U_k}{\lVert U_k\rVert_2},\qquad E_k=E+\widetilde U_k .
$$

Here \(r\) is the **total L2 norm over the full prompt embedding matrix**, not a per-token radius. The addition is performed in float32 and then cast to the model dtype. The **effective radius** is the actual L2 norm after that cast.

Row 0 is the unperturbed reference. A **top-1 flip** at step \(t\) means

$$
f_k(t)=\mathbf 1[\arg\max z_k(t)\ne\arg\max z_0(t)] .
$$

- **Any-flip fraction:** fraction of directions with at least one flip.
- **Window-diverged fraction:** fraction with at least one 50-step window containing at least 25 flips. This is the main binary divergence criterion.
- **First-flip time \(t^{(1)}\):** first step with \(f_k(t)=1\).
- **Window-completion time \(t^{(w)}\):** first step at which a trailing 50-step window contains 25 flips. Because the window has length 50, this time is at least 49.
- **Readout distance \(dh(t)\):** median over directions of \(\lVert h_k(t)-h_0(t)\rVert_2\), where \(h\) is the final readout hidden state after generated step \(t\).
- **Amplification \(A\):** \(dh(T-1)/dh(0)\). It is not reported as meaningful when \(dh(0)=0\).
- **Pass growth \(g_p\):** median over directions of \(dh_{\mathrm{pass}}(p+1,t)/dh_{\mathrm{pass}}(p,t)\). The summary is the geometric mean over pass boundaries.
- **Reference margin \(m_t\):** top-1 minus top-2 logit of the unperturbed row. The normalized margin is \(m_t/\theta\), where \(\theta\) is feedback temperature.
- **Finite-scale exponent:** \(\log S/t_S\), where \(t_S\) is the first step reaching \(S\times dh(0)\). This is the same diagnostic used in `main.tex`; it is not an asymptotic Lyapunov exponent.
- **Precision floor / plateau:** a run is floor-flagged when token divergence occurs without a resolved first-step response, or when the effective radius is below \(10^{-14}\). Identical response signatures across radii flag unresolved plateaus.

Recurrence plots use cosine distance, one global threshold per trajectory giving RR = 0.03, and Theiler = 1. DET is the fraction of recurrence points on diagonal lines of length at least 2; LAM is the fraction on vertical lines of length at least 2. These are descriptive statistics, not chaos classifiers.

## 4. Fine radius calibration: finding the transition instead of the saturated corner

{{SLOW_TABLE}}

![AR horizon-resolved divergence](looped_report/figures/final_fine_ar_horizon.png)

**Figure 1.** AR window-diverged fraction versus requested radius at five horizons. Each curve is a prefix of the same \(T=800\) run. The AR threshold is sharp but horizon-dependent: Ouro-1.4B moves between \(r=0.03\) and \(r=1\), Ouro-2.6B between \(r=1\) and \(r=3\), and Huginn between \(r=30\) and \(r=100\).

![LOOP horizon-resolved divergence](looped_report/figures/final_fine_loop_horizon.png)

**Figure 2.** The same horizon-resolved view for LOOP. The interesting structure is in the ultrafine grid: Ouro-1.4B has an unresolved plateau and then a sharp transition; Ouro-2.6B has a clean partial point; Inkling FP32 has broad partial-divergence regimes.

![AR latency](looped_report/figures/final_fine_ar_latency.png)

**Figure 3.** AR first-flip and window-completion latency. Panels with no token flips are marked explicitly rather than plotted as zero.

![LOOP latency](looped_report/figures/final_fine_loop_latency.png)

**Figure 4.** LOOP latency. The shaded bands are interquartile ranges over perturbation directions. Slow regimes are visible as finite latency at small radius rather than as a binary 0/1 summary.

![Initial-response plateaus](looped_report/figures/final_fine_dh0_plateaus.png)

**Figure 5.** Median \(dh(0)\) versus requested radius. Plateaus mean that several requested radii do not produce independently resolved first-step responses.

![Effective radius](looped_report/figures/final_fine_effective_radius.png)

**Figure 6.** Requested versus effective radius after casting. This is essential at the ultrafine end: a requested \(r=10^{-11}\) can have an effective norm near \(10^{-13}\).

![Hidden growth versus token divergence](looped_report/figures/final_fine_hidden_vs_token.png)

**Figure 7.** Hidden-state amplification \(A\) versus token-level window divergence. Large hidden-state growth can occur without sustained token divergence, especially in the floor-flagged region.

![Growth timescales](looped_report/figures/final_fine_growth_timescales.png)

**Figure 8.** First step reaching 2, 10, or 100 times \(dh(0)\). This is the time-domain counterpart of the finite-scale exponent and remains informative when every token-level curve is saturated.

![First-flip ECDF](looped_report/figures/final_fine_first_ecdf.png)

**Figure 9.** Direction-level ECDF of first-flip time at the selected intermediate radius for each model. A vertical rise means many directions flip at nearly the same step; a curve that never reaches one means some directions never flip.

![Window-completion ECDF](looped_report/figures/final_fine_window_ecdf.png)

**Figure 10.** Direction-level ECDF of sustained-window completion at the same selected radii. The 50-step window imposes a minimum completion time of 49 steps.

![Selected absolute hidden-state response](looped_report/figures/final_fine_selected_dh.png)

**Figure 11.** Absolute readout distance in the selected regimes. LOOP hidden-state separation can be rapid even when token divergence is partial or delayed.

![Selected normalized hidden-state response](looped_report/figures/final_fine_selected_dh_normalized.png)

**Figure 12.** The same curves normalized by \(dh(0)\). Normalization separates the shape of growth from the model-dependent initial response scale.

![Within-token pass amplification](looped_report/figures/final_fine_pass_growth.png)

**Figure 13.** Geometric-mean pass growth across the fine radius grid. Solid lines are \(t=0\); dashed lines are the final token. Strong within-token amplification is not necessary for token divergence in every model.

## 5. Feedback temperature: a second stability axis

The original looped runs used \(\theta=1\). The expanded Ouro sweeps vary \(\theta\) from 0.05 to 4 at fixed radius and \(R\). Lower temperature makes the expected embedding closer to a token embedding; higher temperature makes it smoother.

![Temperature and window divergence](looped_report/figures/final_temp_win.png)

**Figure 14.** LOOP window-diverged fraction versus temperature. The transition is not monotonic in every regime: low temperature can suppress sustained divergence, intermediate temperature can produce delayed partial divergence, and \(\theta=1\) is often already fast.

![Temperature and first-flip latency](looped_report/figures/final_temp_first.png)

**Figure 15.** Median first-flip latency versus temperature. Ouro-2.6B at \(\theta=0.5\), \(r=0.001\) has a median first flip around step 252 on spark.

![Temperature and window completion](looped_report/figures/final_temp_window.png)

**Figure 16.** Median sustained-window completion versus temperature. This is the quantity that distinguishes a genuinely slow regime from a fast hidden-state response with delayed token expression.

![Temperature and pass growth](looped_report/figures/final_temp_pass.png)

**Figure 17.** Within-token pass growth at \(t=0\) versus temperature. Temperature changes the feedback geometry, but token-level transitions are not a simple proxy for first-token pass amplification.

![Prompt dependence of temperature regimes](looped_report/figures/final_temp_prompt_heatmap.png)

**Figure 18.** Window-divergence heatmaps over prompts 0–4 and temperature at fixed radius. The same temperature can be stable, partially divergent, or saturated depending on the prompt.

![Seed-to-seed variability](looped_report/figures/final_temp_seed_scatter.png)

**Figure 19.** Seed-7101 result versus seeds 7102 and 7103 at selected slow-regime cells. Departures from the diagonal quantify variability that a single seed hides.

![Temperature and loop-count interaction](looped_report/figures/final_temp_R_interaction.png)

**Figure 19b.** Temperature response at \(R=2\) versus the main \(R=4\) setting. Loop depth and temperature are not independent stability controls.

## 6. Radius × loop count: recurrence depth as a control parameter

![Radius × R phase maps](looped_report/figures/final_rR_phase_maps.png)

**Figure 20.** Window-diverged fraction over radius and loop count for Ouro-1.4B, Ouro-2.6B, and Huginn. Rows are \(R\); columns are \(r\). The LOOP maps show the direct 0-to-1 progression that motivated the expanded \(R\)-sweeps.

![Radius × R latency maps](looped_report/figures/final_rR_latency_maps.png)

**Figure 21.** Median window-completion step over the same grid. Blank or unreachable cells indicate no qualifying window within the run horizon.

![Divergence versus R at fixed radius](looped_report/figures/final_rR_lines.png)

**Figure 22.** Line-plot view of the phase maps. Non-monotonic AR behavior is visible in Ouro-1.4B, so loop depth cannot be treated as a simple monotonic instability dial.

![Pass growth over radius and R](looped_report/figures/final_rR_pass_growth.png)

**Figure 23.** Within-token pass growth over the same grid. The \(R=2\) and \(R=4\) regimes can have very different amplification even when their token-level divergence fractions are similar.

![Ouro exit diagnostics](looped_report/figures/final_rR_exit.png)

**Figure 24.** Mean expected exit-pass index for Ouro. The total pass count is forced in these runs, so the exit distribution is a diagnostic of internal stopping behavior, not actual variable-length decoding.

## 7. Inkling trained versus Base: matched controls

The Base checkpoint is a pretrained base model, not a random initialization. The matched bfloat16 grid holds architecture, radius, \(R\), prompt, direction count, and horizon fixed. The FP32 fine/ultrafine grid provides a second comparison with the numerical floor removed.

![Matched bfloat16 window-divergence maps](looped_report/figures/final_match_win_phase.png)

**Figure 25.** Matched Inkling trained/Base window-divergence maps in bfloat16. The \(r=0\) column is the direct floor comparison.

![Matched bfloat16 latency maps](looped_report/figures/final_match_latency_phase.png)

**Figure 26.** Matched median window-completion maps. Latency distinguishes checkpoints that have the same final divergence fraction.

![Matched trained/Base curves](looped_report/figures/final_match_trained_base_win.png)

**Figure 27.** Direct trained/Base comparison at each \(R\). Solid lines are trained Inkling; dashed lines are Base.

![Matched prompt consistency](looped_report/figures/final_match_prompt_consistency.png)

**Figure 28.** Prompt-0 versus prompt-1 agreement on the matched grid. Large departures from the diagonal identify cells where a single prompt is misleading.

![Matched pass growth](looped_report/figures/final_match_pass_growth.png)

**Figure 29.** Within-token pass growth for trained and Base Inkling at \(t=0\) and at the final token.

![Matched layer-by-pass response](looped_report/figures/final_match_layer_pass.png)

**Figure 30.** Layer-by-pass perturbation distance at \(r=30\), \(R=3\), prompt 0, LOOP. Blank cells were not executed or not captured.

![Matched token and recurrence summaries](looped_report/figures/final_match_token_rqa.png)

**Figure 31.** Reference-token diversity and readout RP DET at \(R=3\). High DET is not interpreted as chaos; it can arise from periodicity or repeated tokens.

![Inkling FP32 horizon-resolved comparison](looped_report/figures/final_inkling_fp32_horizon.png)

**Figure 32.** FP32 trained/Base comparison over the fine and ultrafine grids. Trained Inkling has slow partial AR and LOOP divergence; Base LOOP is fast and saturated at the smallest tested radii.

![Inkling FP32 latency comparison](looped_report/figures/final_inkling_fp32_latency.png)

**Figure 33.** FP32 trained/Base latency. At \(r=10^{-5}\), trained Inkling LOOP has median first flip 444 and median window completion 471; Base LOOP has median first flip around 30 and window completion around 55.

{{MATCH_TABLE}}

## 8. Prompt replication of the radius threshold

![Prompt replication of radius calibration](looped_report/figures/final_mp_radius_prompts.png)

**Figure 34.** Window-divergence fraction at \(T=800\) versus radius for prompts 0–4. The AR threshold moves with prompt, and the LOOP ultrafine transition is also prompt-dependent.

{{PROMPT_TABLE}}

## 9. Margin regulation and finite-scale growth: direct comparison with `main.tex`

![Margin regulation](looped_report/figures/final_margin_regulation.png)

**Figure 35.** Reference margin \(m_t/\theta\) and median \(dh(t)\) for selected slow regimes. The fraction of steps with \(m_t/\theta<1\) is printed in each panel. This is the direct looped-model counterpart of the margin-regulation argument in `main.tex`.

The earlier manuscript found that trained models saturate when the reference margin becomes large relative to temperature. The new figures show that the same mechanism is present, but **temperature can move the system into and out of the low-margin regime**. A run can therefore be slow because it stays in a low-margin soft-feedback regime, not because the network has stopped amplifying.

![Finite-scale growth](looped_report/figures/final_fsle.png)

**Figure 36.** Finite-scale exponent \(\log S/t_S\) for selected LOOP runs. This uses the same definition as `main.tex`. A downward slope indicates slowing growth before saturation; it is not an asymptotic Lyapunov estimate.

## 10. Recurrence and phase portraits

![Ouro LOOP recurrence across R](looped_report/figures/final_rp_ouro_loop_R.png)

**Figure 37.** LOOP readout recurrence plots across loop count at an intermediate radius for Ouro-1.4B and Ouro-2.6B.

![Ouro AR/LOOP phase portraits](looped_report/figures/final_pca_ouro_ar_loop.png)

**Figure 38.** Two-dimensional PCA projections of reference readout states. These are visual summaries, not reconstructed attractors.

![Huginn LOOP recurrence across R](looped_report/figures/final_rp_huginn_loop_R.png)

**Figure 39.** Huginn LOOP readout recurrence plots across loop count at an intermediate radius.

![Huginn AR/LOOP phase portraits](looped_report/figures/final_pca_huginn_ar_loop.png)

**Figure 40.** Huginn reference readout phase portraits for AR and LOOP across loop count.

![Matched Inkling recurrence](looped_report/figures/final_rp_inkling_trained_base.png)

**Figure 41.** Matched trained/Base Inkling LOOP recurrence plots at \(r=0,30,100\), \(R=3\).

![Matched Inkling phase portraits](looped_report/figures/final_pca_inkling_trained_base.png)

**Figure 42.** Matched trained/Base phase portraits with color encoding time.

{{RP_TABLE}}

## 11. What is established, and what is not

**Established by the expanded data:**

- AR divergence is threshold-like, but the threshold depends on horizon, prompt, precision, and recurrence depth.
- TF and replay remain strong controls: in the original main runs they removed sustained token divergence even when hidden states separated.
- Closed-loop feedback is a genuine instability mechanism, but it is not always fast or saturated. Temperature and \(R\) provide controllable slow regimes.
- FP32 can reveal dynamics hidden by the bfloat16 floor, especially in Inkling.
- The pretrained Inkling Base checkpoint is not equivalent to a random initialization and is not uniformly more stable than the trained checkpoint.
- Prompt and seed variability are large enough that single-run intermediate fractions must be interpreted cautiously.

**Not established:**

- No positive asymptotic Lyapunov exponent is measured.
- No operator-level Jacobian or spectral-norm analysis is performed for the looped models. Pass growth is an end-to-end perturbation measurement, not a block Jacobian.
- High DET, LAM, token periodicity, or PCA loops are not treated as proof of chaos.
- The requested radius is not assumed to equal the effective radius after dtype casting.
- A fit or threshold on one prompt is not promoted to a universal law.
- Random-initialization controls from the first campaign are not used as a substitute for the pretrained Base checkpoint.

## 12. Bottom line

The first looped report answered “does closed-loop feedback amplify?” The expanded campaign answers the more useful question: **under what conditions is the amplification slow, partial, or absent?** The answer is a control landscape rather than a single critical radius. Recurrence depth, feedback temperature, precision, prompt, and checkpoint choice all move the system between regimes. The most important new result is that the interesting dynamics often live just below the saturated corner, and that bfloat16 or a short horizon can hide them entirely.

All numerical claims are tied to the saved run directories and analysis CSVs. The separate methods note lists the exact queues, horizons, direction counts, and output paths.
