# Looped language models III: recurrence depth, component mechanisms, and token-triggered divergence

**Cross-model campaign with trained, Base, and random controls**

Generated {{GENERATED_UTC}}. This consolidated report replaces the earlier `looped_report` while leaving `unified.md` and `unified.pdf` untouched. It emphasizes recurrence depth $R$, feedback interpolation, hidden-state amplification, architecture-level interventions, and the conditions under which a stable or periodic argmax stream changes token.

## Executive summary

{{EXEC_SUMMARY}}

The central distinction is between **a stable token rule** and **a stable state trajectory**. A fixed argmax or short token cycle does not imply that the recurrent hidden state has stopped moving. Recurrence depth is studied here as a control parameter, not as a proxy for inference speed or model quality.

## 1. Definitions, measurements, and controls

Let $E\in\mathbb R^{P\times d}$ be a prompt embedding matrix and $\Phi:\mathcal V\to\mathbb R^d$ the token-embedding map. For direction $k$,
$$
U_k\sim\mathcal N(0,I_{Pd}),\qquad \widetilde U_k=r\frac{U_k}{\lVert U_k\rVert_2},\qquad E_k=E+\widetilde U_k .
$$
The perturbation radius $r$ is the total L2 norm over the prompt embedding matrix. Row 0 is the unperturbed reference. All main finite-radius comparisons use resolved FP32 perturbations at $r=0.001$; the earlier bfloat16 $r=0$ Inkling floor artifact is excluded from sensitivity claims.

At generated-token index $t$, row $k$ has logits $z_t^{(k)}$. The feedback rules are
$$
\begin{aligned}
\text{AR:}\quad &x_k(t+1)=\Phi(\arg\max_v z_t^{(k)}(v)),\\
\text{LOOP:}\quad &p_t^{(k)}=\operatorname{softmax}(z_t^{(k)}/T),\qquad
x_k(t+1)=\sum_v p_t^{(k)}(v)\Phi(v),\\
\text{LOOP}_\alpha:\quad &x_k(t+1)=\alpha\sum_v p_t^{(k)}(v)\Phi(v)
 +(1-\alpha)\Phi(\arg\max_v z_t^{(k)}(v)).
\end{aligned}
$$
Here $T$ is feedback temperature, $R$ is the number of recurrent passes per generated token, and $N_{\mathrm{gen}}$ is the generation horizon. The interpolation endpoints are $\alpha=0$ (hard feedback) and $\alpha=1$ (pure expected-embedding feedback). AR supplies an additional hard-feedback control.

An argmax flip is
$$
f_k(t)=\mathbf 1[\arg\max z_t^{(k)}\ne\arg\max z_t^{(0)}].
$$
The primary token statistic is the fraction of directions with at least 25 flips in some trailing 50-token window. This is deliberately stricter than a single flip. Independent per-row CRN sampling is analyzed separately: an argmax flip predicts a possible change in the greedy rule, not a guaranteed change in a stochastic emitted token.

The normalized hidden-state response is
$$
a_t=\frac{\operatorname{median}_k\lVert h^{(k)}(t)-h^{(0)}(t)\rVert_2}
{\operatorname{median}_k\lVert h^{(k)}(1)-h^{(0)}(1)\rVert_2}.
$$
Thus $a_t=1$ is neutral, $a_t>1$ is amplification, and $a_t<1$ is contraction. Within-token pass gain is
$$
g_p(t)=\operatorname{median}_k\frac{\lVert\delta h^{(k)}_{p+1}(t)\rVert}
{\lVert\delta h^{(k)}_{p}(t)\rVert},\qquad g_p=1\ \text{neutral}.
$$
State closure is net displacement divided by path length in a PCA projection. A small closure ratio is descriptive evidence for recurrence, not proof of a fixed attractor or chaos. Token periodicity is scored on the second half of the stream; horizon dependence is reported explicitly.

### Controls and interpretation

- AR isolates the effect of changing from hard to continuous feedback and is approximately $R$-independent in these runs.
- LOOP interpolation separates hard-feedback effects from expected-embedding effects.
- Inkling Base is the pretrained looped checkpoint released before post-training; it is **not** a random initialization.
- Random Ouro controls test whether high-temperature stabilization is generic to the architecture and optimization procedure.
- Attention and MLP branch interventions begin after prefill, so prompt representations and the initial perturbation are matched across conditions.
- Prompt, direction, seed, horizon, and host replication test robustness. A result on one prompt is not promoted to a universal law.

{{INVENTORY_TABLE}}

## 2. Recurrence depth is a bifurcation parameter

![Cross-model recurrence-depth overview](looped_report/figures/campaign_R_overview.png)

**Figure 1.** Sustained argmax divergence, final hidden-state amplification, and late token periodicity versus $R$. LOOP curves are colored by model; the dashed gray AR control is approximately independent of $R$. The response is non-monotonic in several models, so $R$ is not a simple monotonic instability dial.

![Recurrence-depth phase maps](looped_report/figures/campaign_R_phase_maps.png)

**Figure 2.** LOOP phase maps for six checkpoints. Each column is one model; rows measure token divergence, hidden-state amplification, periodicity, token concentration, and predictive entropy. Medians aggregate prompts. These maps identify transition cells without overploting raw trajectories.

{{TRANSITION_TABLE}}

The transition table reports the first $R$ crossing sustained token divergence, $a_{N_{\mathrm{gen}}}\ge2$, and period score at least $0.9$, together with the number of amplification turning points. A crossing is a finite-horizon descriptor, not an asymptotic bifurcation proof. The non-monotonicity and the separation between token and state thresholds are the robust observations.

![State geometry across recurrence depth](looped_report/figures/campaign_R_state_geometry.png)

**Figure 3.** State closure, late state speed, two-dimensional PCA variance, and participation ratio versus $R$. LOOP is colored; AR is dashed gray. The four quantities distinguish a closed recurrent trajectory from rapid open drift and from a broad high-dimensional state footprint.

## 3. Token divergence and hidden-state amplification can separate

![Token-state decoupling](looped_report/figures/campaign_token_state_decoupling.png)

**Figure 4.** Each point is one recurrence depth, with selected $R$ values labeled. The horizontal line marks neutral amplification and the vertical line marks half of directions sustaining token divergence. Points far from either axis boundary demonstrate that token divergence and hidden-state amplification are different regimes.

![Return maps](looped_report/figures/campaign_return_maps.png)

**Figure 5.** State trajectories and lagged return maps in a PCA basis fitted within each selected run. Color encodes time; the dashed diagonal is the identity map. Compact return clouds support recurrence, while an open cloud supports continuing drift. Neither is treated as a proof of chaos.

![Periodicity across horizons](looped_report/figures/campaign_period_horizon.png)

**Figure 6.** Late token-period score at the broad-sweep horizon and at the longer state-geometry horizon. A period that changes with $N_{\mathrm{gen}}$ is evidence for a recurrent regime, not a demonstrated fixed attractor. This comparison directly tests whether apparent periodicity is a short-horizon artifact.

{{R_CELL_TABLE}}

The robust claim is narrower than “looped models have attractors”: **$R$ changes token periodicity, state closure, and hidden-state gain, and those changes need not occur at the same $R$.** Some cells are token-stable but state-amplifying; others are token-periodic while the state continues to drift.

## 4. Continuous feedback organizes the dynamics

![Feedback interpolation](looped_report/figures/campaign_feedback_alpha.png)

**Figure 7.** Feedback interpolation over $R$ and $\alpha$. The $\alpha=0$ column is the hard/AR control and $\alpha=1$ is pure expected-embedding feedback. Rows measure token divergence, state amplification, entropy, and normalized margin. This separates effects of feedback softness from effects of recurrence depth.

The interpolation is mechanistically important: if a transition moves continuously with $\alpha$, it is consistent with a feedback-induced change in the recurrent map. If it appears only at $\alpha=1$, hard argmax feedback alone is insufficient. Prompt-replicated interpolation jobs test whether the transition location is stable.

## 5. When silent state drift changes the token

![Argmax-flip conditions](looped_report/figures/campaign_trigger_conditions.png)

**Figure 8.** Reference margin, predictive entropy, and amplification at the first sustained argmax change, summarized over key $R$ cells and seeds. These are event conditions, not causal estimates by themselves.

![Joint trigger hazard](looped_report/figures/campaign_trigger_hazard.png)

**Figure 9.** First-flip events compared with all pre-first-flip control times. The heatmaps show log enrichment over margin and amplification bins; the lower panels show the marginal margin distributions. Red regions are enriched for first flips. Low margin and large hidden-state response are evaluated jointly rather than treated as interchangeable explanations.

{{TRIGGER_TABLE}}

The trigger analysis answers a different question from the phase maps: not merely whether a run diverges, but what the reference distribution and hidden-state response look like immediately before the first argmax change. A fixed token with large $a_t$ is “silent” only until the distribution crosses a decision boundary; a periodic token stream can remain on that boundary without settling to a fixed state.

![Independent versus shared sampling](looped_report/figures/campaign_sampling_controls.png)

**Figure 10.** Independent per-row sampling versus a shared-token sampling control. Independent sampling includes emission noise; shared sampling holds the reference emitted token fixed across perturbed rows. Together with argmax flips, this separates sampling variability from sensitivity of the feedback trajectory.

## 6. Which architecture components amplify the perturbation?

![Layer-resolved mechanism](looped_report/figures/campaign_layer_mechanism.png)

**Figure 11.** Adjacent-layer change in log perturbation norm within each recurrent pass, early and late, for AR and LOOP. Zero is neutral. This localizes where norm growth is visible but is not by itself a causal intervention.

![Causal component ablations](looped_report/figures/campaign_component_ablation.png)

**Figure 12.** Attention and MLP branch ablations after prefill. Each cell is the change relative to the matched no-intervention run at the common $t=400$ horizon. Blue means the ablation reduced amplification or token divergence; red means it increased it. Layer sweeps identify where a branch is necessary for the measured response.

![Component dose response](looped_report/figures/campaign_component_dose.png)

**Figure 13.** Partial scaling of attention and MLP outputs at a middle recurrent layer. A dose response is stronger evidence for a causal contribution than a single ablation, and it tests whether complete branch removal merely destroys the model's ability to generate.

{{COMPONENT_TABLE}}

The scientific distinction is between **localization** and **causation**. Layer probes show where perturbation norm changes; branch interventions test whether changing that component changes the amplification and token-trigger phenotype. Both are needed before attributing the effect to attention, MLP computation, or their interaction through recurrence.

## 7. High-temperature stabilization is learned, not generic

![Temperature-by-recurrence phase maps](looped_report/figures/campaign_temp_R_learned.png)

**Figure 14.** Feedback temperature $T$ versus recurrence depth $R$ for trained Ouro, random Ouro, trained Inkling, and Inkling Base. Rows measure top-token concentration, late entropy, normalized margin, and hidden-state amplification. This is the central trained-versus-generic control: the same architecture and sampling rule are compared under learned and random weights.

![Prompt robustness at high temperature](looped_report/figures/campaign_temp_prompt_robustness.png)

**Figure 15.** Top-token concentration at $R=4$ across temperatures and prompts. Replication across prompts tests whether a degenerate learned fixed point is a prompt-specific accident or a repeatable checkpoint-level regime.

{{HIGH_T_TABLE}}

A high concentration of one argmax token is a degenerate token fixed point even when predictive entropy remains high. It is not evidence that the hidden state is fixed. Random controls are essential: smoothing the feedback distribution is not sufficient by itself to produce the learned high-temperature regime. Inkling Base provides a separate pretrained-versus-post-trained comparison within the same looped architecture.

![Causal temperature switches](looped_report/figures/deep_temp_switch.png)

**Figure 16.** Exact-cache temperature switches test reversibility. Escaping a high-temperature fixed point after switching back to $T=1$ distinguishes a reversible feedback regime from an absorbing state.

## 8. Inkling trained versus Base: recurrence, latency, and long-horizon drift

![Inkling trained-Base recurrence curves](looped_report/figures/campaign_inkling_trained_base.png)

**Figure 17.** Trained and Base Inkling across $R$: token divergence, amplification, entropy, periodicity, first-flip latency, and state closure. “Faster” refers only to earlier token divergence, not inference speed.

![Long-horizon Inkling response](looped_report/figures/campaign_long_inkling.png)

**Figure 18.** Long-horizon LOOP response with token-change rasters. The response is smoothed only for display; metrics use unsmoothed arrays. A fixed or periodic token stream can coexist with continuing hidden-state amplification and late response growth.

{{LONG_TABLE}}

The trained/Base comparison is most informative when it changes the $R$-response curve, not merely one endpoint. Post-training can alter token latency, state gain, and periodicity differently; the report therefore does not reduce the comparison to a single “more stable” label.

## 9. Perturbation-subspace geometry

![Perturbation subspace across R](looped_report/figures/campaign_perturbation_subspace.png)

**Figure 19.** Participation ratio and alignment of successive perturbation increments from all-row state saves. LOOP can concentrate and align perturbations at particular $R$, while AR supplies the hard-feedback control. A low-dimensional perturbation subspace is not the same claim as a low-dimensional state attractor.

## 10. Supporting controls from the earlier campaign

![AR threshold control](looped_report/figures/deep_ar_threshold.png)

**Figure 20.** Horizon-dependent AR threshold crossing. This remains the baseline against which recurrent feedback effects are interpreted.

![Finite-window growth laws](looped_report/figures/deep_powerlaws.png)

**Figure 21.** Normalized response on log-log axes. Power-law fits are finite-window descriptors, not Lyapunov exponents.

![Numerical-floor control](looped_report/figures/final_inkling_zero_radius_floor.png)

**Figure 22.** The bfloat16 zero-radius Inkling artifact. Finite-radius conclusions use resolved FP32 perturbations.

## 11. What is established, and what is not

**Established by the campaign:**

- $R$ is a repeatable control parameter for token periodicity, state closure, and hidden-state gain across multiple looped checkpoints.
- Token divergence and hidden-state amplification can separate; a stable argmax stream is not a fixed-state certificate.
- Feedback interpolation and hard-feedback controls distinguish expected-embedding dynamics from argmax feedback.
- First-flip conditions can be measured against matched pre-flip controls, including margin, entropy, and amplification.
- Layer probes localize norm changes, and branch interventions test causal contributions from attention and MLP components.
- Trained, Base, and random controls separate learned high-temperature regularization from generic feedback smoothing.
- Prompt, seed, direction, horizon, and host replication expose where transitions are robust and where they are conditional.

**Not established:**

- No positive asymptotic Lyapunov exponent is measured.
- PCA loops, return maps, recurrence statistics, and finite-horizon periodicity are not proofs of chaos.
- A finite-window power-law exponent is not a universal growth law.
- A branch ablation identifies necessity under that intervention, not a unique parameterization of the recurrent map.
- A transition on one prompt is not promoted to an architecture-wide law.

## 12. Reproducibility and analysis artifacts

All figures are generated from atomic `softloop.npz` plus `meta.json` pairs. The queue worker skips a job only when both files exist, retries failed jobs without discarding completed outputs, and isolates per-job exceptions. Broad sweeps use minimal telemetry; state geometry, trigger analysis, layer mechanism, and temperature analyses use full telemetry. Readout-only state grids avoid unnecessary pass/layer arrays.

The analysis writes `campaign_runs.csv`, `campaign_transitions.csv`, `campaign_trigger_events.csv`, `campaign_trigger_hazard.csv`, `campaign_layer_gain.csv`, `campaign_component_effects.csv`, and the figure files. Metrics use $T$ for temperature, $t$ for token index, $N_{\mathrm{gen}}$ for horizon, and $r$ for perturbation radius throughout.

{{ROBUSTNESS_PARAGRAPH}}
