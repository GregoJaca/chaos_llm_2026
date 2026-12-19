# Looped language models II: slow divergence, loop-count phase maps, and matched Inkling controls

**Expanded fine-radius, long-horizon, multi-prompt, and radius × loop-count study**

Generated {{GENERATED_UTC}}. This report replaces the saturated summary style of the first report with figures that resolve where divergence is still developing. Exact run recipes and file-format details are in the separate [methods note](looped_expanded_methods.md).

## What this campaign asks

1. Can closed-loop feedback be tuned into a **slow divergence regime** rather than an immediate saturation at 1.00?
2. How does the answer change with generation horizon, prompt-embedding radius, and loop count?
3. Does the pretrained **Inkling-2-Mini-Base** checkpoint behave differently from the trained Inkling model when both are measured on the same radius × loop-count × prompt grid?
4. Which within-token pass dynamics track the token-level divergence, and which do not?

The first campaign used one prompt and often selected the first radius that already gave full window divergence. The expanded campaign adds \(r=0\) floors, much smaller radii, \(T=800\), \(K=32\), prompt replication, and matched trained/Base grids.

## 1. Fine radius calibration: avoiding the saturated corner

{{SLOW_TABLE}}

`floor flag = 1` means the run has token divergence but no resolved first-step hidden-state response; it is not treated as a clean slow regime.

![Figure 1. AR window-diverged fraction versus radius at five horizons. Each curve is a prefix of the same T=800 run. A flat curve at 1.00 means the selected radius is already saturated; a rising curve means the horizon materially changes the conclusion.](looped_report_v2/figures/exp_fine_ar_horizon.png)

**Figure 1.** AR calibration with horizon made explicit. The \(r=0\) runs are omitted from the log axis and are used separately to measure the numerical floor.

![Figure 2. LOOP window-diverged fraction versus radius at five horizons. This is the direct test of whether smaller radii produce useful, slower closed-loop divergence.](looped_report_v2/figures/exp_fine_loop_horizon.png)

**Figure 2.** Closed-loop calibration with horizon made explicit. Radii near the floor separate the numerical/batch effect from perturbation-driven divergence; intermediate radii expose the transition instead of hiding it at 1.00.

![Figure 2b. Zero-radius floor. Left: window-diverged fraction at T=800 when every row receives identical input. Right: median first-step readout distance on a symmetric-log scale.](looped_report_v2/figures/exp_fine_zero_floor.png)

**Figure 2b.** The \(r=0\) floor is measured directly. FP32 runs that remain exactly zero provide a clean baseline for interpreting the smallest positive radii.

![Figure 2c. Requested radius versus the effective L2 norm after casting the perturbed embeddings to the model dtype. The dashed line is exact agreement.](looped_report_v2/figures/exp_fine_effective_radius.png)

**Figure 2c.** Ultrafine perturbations can be changed by dtype casting. The effective radius is therefore reported alongside the requested radius rather than assuming the two are identical.

![Figure 2d. Median first-step hidden-state response versus requested radius. Plateaus mean that several requested radii produce the same resolved response and should not be interpreted as distinct dynamical regimes.](looped_report_v2/figures/exp_fine_dh0_plateaus.png)

**Figure 2d.** Response plateaus are a direct check against over-interpreting ultrafine radii. A window fraction on a plateau is reported, but not treated as a precisely tunable threshold.

![Figure 3. LOOP latency versus radius. The green curve is the median first top-1 flip; purple is the median step at which a full 25-in-50 window has been completed. Shaded bands are interquartile ranges over perturbation directions.](looped_report_v2/figures/exp_fine_loop_latency.png)

**Figure 3.** Latency to first flip and to sustained divergence. The second curve is the more relevant one for the window-divergence criterion: a first flip does not imply a sustained change.

![Figure 4. ECDF of time to a completed 25-in-50 window at the radius whose T=800 LOOP window fraction is closest to 0.5. Each curve shows the fraction of perturbation rows that have reached sustained divergence by a given step.](looped_report_v2/figures/exp_fine_window_ecdf.png)

**Figure 4.** Distribution of time to sustained divergence at selected intermediate radii. This replaces a single median with the full direction-level response and avoids CRN, REPLAY, and TF so the AR/LOOP contrast is not diluted.

![Figure 4b. ECDF of the first top-1 flip at the same selected radii. Unlike the 25-in-50 completion time, this quantity is not bounded below by the 50-step window length.](looped_report_v2/figures/exp_fine_firstflip_ecdf.png)

**Figure 4b.** First-flip distributions resolve direction-to-direction timing that the window-completion ECDF compresses.

![Figure 5. Median readout hidden-state distance for AR and LOOP at the selected intermediate radius. The vertical axis is logarithmic.](looped_report_v2/figures/exp_fine_selected_dh.png)

**Figure 5.** Absolute hidden-state response in the selected slow regimes. The curves show whether token divergence is accompanied by gradual hidden-state separation or by an abrupt transition.

![Figure 6. The same hidden-state curves normalized by dh(0). This separates the shape of growth from the model-dependent initial response scale.](looped_report_v2/figures/exp_fine_selected_dh_normalized.png)

**Figure 6.** Normalized response. A value above one means the perturbation has grown relative to its first-step response; it is not a Lyapunov exponent.

![Figure 6b. Hidden-state growth ratio versus token-level window divergence. Each point is one positive radius; color distinguishes AR from LOOP.](looped_report_v2/figures/exp_fine_hidden_vs_token.png)

**Figure 6b.** Hidden-state growth and sustained token divergence can separate. Points on the left with large growth ratios are cases where the network state changes but the greedy token stream does not meet the window criterion.

![Figure 6c. Hidden-state growth timescales. Each curve is the first step at which median dh(t) reaches 2, 10, or 100 times dh(0); points at T=800 mean the factor was not reached.](looped_report_v2/figures/exp_fine_growth_timescales.png)

**Figure 6c.** Growth timescales remain informative even when every token-level curve is saturated at 1.00. This is the direct measure for the slow hidden-state dynamics seen in the first report's Ouro-2.6B LOOP curve.

![Figure 7. Geometric-mean within-token pass growth across the fine radius grid. Solid lines are t=0; dashed lines are the final token. AR is blue and LOOP is green.](looped_report_v2/figures/exp_fine_pass_growth.png)

**Figure 7.** Within-token amplification versus radius. This tests whether the radii that produce slow token divergence also produce slow or weak within-token amplification.

## 2. Radius × loop-count phase maps

![Figure 8. Window-diverged fraction heatmaps over radius and loop count for Ouro-1.4B, Ouro-2.6B, and Huginn-0125. Rows are loop count; columns are radius.](looped_report_v2/figures/exp_rR_phase_maps.png)

**Figure 8.** Radius × \(R\) phase maps. The useful information is the shape of the transition: where LOOP moves from 0 to 1 as \(R\) increases, and where AR remains below the window criterion.

![Figure 8b. Window-diverged fraction versus loop count at each fixed radius. This is the line-plot view of the phase maps.](looped_report_v2/figures/exp_rR_lines.png)

**Figure 8b.** The same phase-map data as curves. The LOOP panels make the 0-to-1 progression over \(R\) explicit instead of requiring the reader to infer it from color.

![Figure 9. LOOP within-token pass growth versus loop count, with one curve per radius. Solid lines are t=0; dashed lines are the final token.](looped_report_v2/figures/exp_rR_pass_growth.png)

**Figure 9.** Pass amplification over the same radius × \(R\) grid. Comparing this with Figure 8 separates within-token growth from divergence accumulated over generated-token steps.

![Figure 9b. LOOP readout recurrence plots across loop count at the most intermediate R=4 radius for each Ouro model.](looped_report_v2/figures/exp_rp_ouro_loop_R.png)

**Figure 9b.** Recurrence structure across \(R\). Repeated diagonal patterns indicate repeated local state sequences; they do not by themselves establish chaos.

![Figure 9c. Reference readout phase portraits for AR and LOOP across loop count. Points are colored by mode; circles mark the start and crosses the end.](looped_report_v2/figures/exp_pca_ouro_ar_loop.png)

**Figure 9c.** Two-dimensional PCA projections of the reference readout trajectories. These are visual summaries of high-dimensional states, not reconstructed attractors.

![Figure 9d. Ouro mean expected exit-pass index versus radius for each loop count. The total pass count is forced in these runs; the exit probabilities are diagnostics, not variable-length decoding.](looped_report_v2/figures/exp_rR_exit.png)

**Figure 9d.** Adaptive-exit diagnostics. A shift in expected exit index shows that the perturbation changes the model's internal stopping distribution even when the total number of executed passes is fixed.

## 3. Inkling trained versus Base on the same grid

The Base checkpoint is a pretrained base model, not a random initialization. It is compared here at identical \(r\), \(R\), prompt, direction count, and horizon. The \(r=0\) column is especially important: it measures the floor without adding a perturbation.

![Figure 10. Matched Inkling window-divergence phase maps. Top row: trained Inkling. Bottom row: Base. Left: AR. Right: LOOP.](looped_report_v2/figures/exp_match_win_phase.png)

**Figure 10.** Trained/Base window-divergence maps. Differences at \(r=0\) indicate a floor or batch-level effect; differences at positive radius indicate a different perturbation response.

![Figure 11. Matched Inkling latency phase maps. Color is the median step at which a 25-in-50 window is complete.](looped_report_v2/figures/exp_match_latency_phase.png)

**Figure 11.** Trained/Base latency maps. This distinguishes “both diverge” from “both diverge on the same timescale.”

![Figure 12. Window-diverged fraction versus radius, with one line per loop count. Solid lines are trained Inkling; dashed lines are Base.](looped_report_v2/figures/exp_match_trained_base_win.png)

**Figure 12.** Direct trained/Base curves. The comparison is made within each \(R\), so loop depth is not confounded with checkpoint choice.

![Figure 13. Prompt-to-prompt consistency of the matched runs. Each point is one radius × R cell; the diagonal is exact agreement.](looped_report_v2/figures/exp_match_prompt_consistency.png)

**Figure 13.** Prompt replication. Large departures from the diagonal mean that a single-prompt result should not be treated as a model-wide constant.

![Figure 14. Within-token pass growth across radius and loop count for trained Inkling and Base.](looped_report_v2/figures/exp_match_pass_growth.png)

**Figure 14.** Matched pass dynamics. The trained/Base contrast is evaluated at both the first and final token, not only at \(t=0\).

![Figure 15. Layer-by-pass perturbation distance at token 0 for LOOP, r=30, R=3, prompt 0. Left: trained. Right: Base. Blank cells were not executed or not captured.](looped_report_v2/figures/exp_match_layer_pass.png)

**Figure 15.** Matched layer × pass response. This is a spatial view of where the perturbation separates within one token, complementary to the token-level phase maps.

![Figure 16. Reference-token diversity and readout RP determinism at R=3 for trained and Base Inkling.](looped_report_v2/figures/exp_match_token_rqa.png)

**Figure 16.** Token diversity and recurrence summaries. High DET is descriptive and can arise from periodicity; it is not used as a chaos label.

![Figure 16b. Matched Inkling trained/Base LOOP readout recurrence plots at r=0, 30, and 100 with R=3.](looped_report_v2/figures/exp_rp_inkling_trained_base.png)

**Figure 16b.** Direct recurrence comparison at matched settings. The \(r=0\) column is the cleanest check of whether the two checkpoints have different reference dynamics even without a perturbation.

![Figure 16c. Matched Inkling trained/Base phase portraits at the same settings. Color encodes token step; red circles mark the start and black crosses the end.](looped_report_v2/figures/exp_pca_inkling_trained_base.png)

**Figure 16c.** Phase-portrait view of the same reference trajectories. PCA is fitted separately to each trajectory, so the panels compare geometry rather than absolute coordinate location.

## 4. Prompt replication in the slow regimes

![Figure 17. AR window divergence at T=800 for prompts 1 and 2 in the low-radius regimes.](looped_report_v2/figures/exp_mp_ar_prompts.png)

**Figure 17.** AR prompt replication. The prompt-0 fine sweep uses \(K=32\); the replication runs use \(K=16\), so small differences in fraction resolution are expected.

![Figure 18. LOOP window divergence at T=800 for prompts 1 and 2 in the low-radius regimes.](looped_report_v2/figures/exp_mp_loop_prompts.png)

**Figure 18.** LOOP prompt replication. Consistent ordering across prompts is stronger evidence than a single intermediate fraction.

## 5. Feedback temperature: changing the closed-loop dynamics

Radius is not the only control. LOOP feeds the probability-weighted expected embedding at temperature 1.0 in the main campaign. Lower temperature makes that embedding closer to a token embedding; higher temperature makes it smoother. This sweep holds radius and loop count fixed while varying temperature.

![Figure 19. LOOP window-diverged fraction versus feedback temperature at three radii per model.](looped_report_v2/figures/exp_temp_win.png)

**Figure 19.** Temperature can move the system between saturated and non-saturated regimes even when radius is fixed. Temperature 1.0 is the setting used in the first report.

![Figure 20. Median first-flip latency versus feedback temperature.](looped_report_v2/figures/exp_temp_latency.png)

**Figure 20.** First-flip latency across temperature. A slower regime is useful only if it also produces measurable direction-to-direction variation.

![Figure 21. Median step completing a 25-in-50 window versus feedback temperature.](looped_report_v2/figures/exp_temp_window_latency.png)

**Figure 21.** Sustained-divergence latency across temperature. This is the temperature counterpart of the radius latency curves.

![Figure 22. Within-token pass growth at t=0 versus feedback temperature.](looped_report_v2/figures/exp_temp_pass_growth.png)

**Figure 22.** Pass amplification across temperature. This tests whether the temperature-induced change in token divergence is accompanied by a change in within-token hidden-state growth.

## 6. What the expanded figures support

{{SYNTHESIS}}

The main deliverable is the set of phase maps and latency curves, not a single “critical radius.” A radius is useful only together with its horizon and loop count. The matched Inkling grid similarly treats checkpoint, radius, loop count, and prompt as separate axes rather than collapsing them into one divergence number.
