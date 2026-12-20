# Looped language models II: slow divergence, temperature control, and trained/Base dynamics

**Expanded fine-radius, long-horizon, multi-prompt, and radius × loop-count study**

Generated 2026-12-20 22:17 UTC. This report is the figure-first continuation of the earlier looped-model campaign. It is deliberately separate from `unified.md` / `unified.pdf` and from the first saturated looped report. Exact recipes and file-format details are in the separate [methods note](looped_expanded_methods.md).

## Executive summary

- The AR threshold is real but not a single number: it moves with horizon, prompt, and loop count, and precision can hide its location. Ouro-1.4B transitions over \(r=0.1\)–\(1\), Ouro-2.6B over \(r=1\)–\(3\), and Huginn over \(r=30\)–\(100\).
- Ouro-2.6B has a clean ultrafine partial regime at \(r=3\times10^{-10}\): 81.25% window divergence, median first flip 45, median window completion 83, with a resolved \(dh(0)\). The nearby \(r=10^{-10}\) point is floor-flagged and is not treated as a clean threshold.
- FP32 removes the bfloat16 floor in Inkling. At \(r=0.001\), trained Inkling LOOP has 46.9% window divergence with median first flip 630 and median window completion 663; AR has 50% with median first flip 657. Seeds 7102 and 7103 replicate the slow partial regime and its latency. The matched bfloat16 grid diverges even at \(r=0\), so those zero-radius runs are treated as numerical-floor artifacts.
- The pretrained Inkling Base checkpoint is not a random initialization and is not more stable in LOOP: at \(r=0.001\), Base reaches 100% window divergence with median first flip 32, while trained Inkling is still partial and slow. Seeds 7102 and 7103 replicate this contrast; Base AR remains stable.
- Temperature is a second stability axis. Ouro and Huginn occupy a bounded instability window rather than diverging monotonically with temperature; high temperature suppresses divergence again. The transition depends strongly on prompt, seed, and direction count: at Ouro-2.6B \(r=0.001\), \(\theta=0.25\) diverges on prompts 0, 3, and 4 but not on prompts 1 and 2.
- Seeded random-initialization controls are strongly checkpoint-specific. Ouro-1.4B random weights diverge quickly even at \(\theta=2\), where trained weights suppress divergence, whereas Ouro-2.6B random LOOP controls remain stable at the selected cells. High-temperature stabilization is training-dependent rather than a generic property of expected-embedding feedback.
- Loop count \(R\) is a genuine control parameter, but not a monotonic dial: Ouro-1.4B AR is non-monotonic in \(R\), and Huginn LOOP at \(r=0.1\) is stable at \(R=2\), fully divergent at \(R=4\), stable again at \(R=8\), and divergent at \(R=16\).
- The results extend `main.tex`: the AR threshold remains useful, but margin regulation is conditional rather than sufficient—high temperature gives low normalized margin with collapsing feedback gain. Looped models also add slow regimes, precision-hidden dynamics, and a trained/Base contrast that differs from the earlier random-control behavior.

The central question is not whether a looped model can diverge. It is **when divergence is slow, partial, precision-limited, prompt-dependent, or changeable without changing the architecture**. The expanded campaign was designed around those questions.

## 1. Relation to the earlier `main.tex` results

The earlier manuscript studied standard Transformers, Mamba, and a random Transformer control. Its most relevant conclusions were:

1. Greedy AR divergence is a discrete threshold crossing at low-margin tokens; teacher forcing and replay remove sustained divergence.
2. Closed-loop expected-embedding feedback amplifies perturbations, but trained models saturate when the reference logit margin becomes large relative to temperature.
3. A random control can remain in a low-margin, slowly amplifying regime.
4. Recurrence plots are descriptive: high DET or LAM can arise from simple repetition and is not standalone evidence of chaos.

The looped-model campaign is consistent with the core AR/TF/replay distinction established earlier, and its expanded AR/LOOP measurements add three qualitatively new facts:

- **Recurrence depth is a control parameter.** Changing the number of loop passes \(R\) can move a model from no sustained divergence to full divergence at fixed radius, and the response is not monotonic in every model.
- **Temperature is a second stability axis.** In Ouro, lowering the soft-embedding temperature can suppress or delay sustained token divergence; an intermediate temperature can restore fast divergence, while sufficiently high temperature suppresses it again. The transition is prompt-dependent.
- **Precision can hide the interesting regime.** In bfloat16, Inkling appeared to diverge quickly. In FP32, the same checkpoint has slow, partial divergence with median first flips around 630–657 steps at \(r=0.001\). The pretrained Base checkpoint is much faster in LOOP than the trained checkpoint, opposite to the earlier random-Transformer control.

**Table 1.** Direct mapping from the earlier manuscript to the expanded looped-model evidence.

| Topic | Earlier main.tex | New looped-model result |
|---|---|---|
| AR divergence | Threshold crossing at low-margin tokens; TF/replay remove sustained divergence | Confirmed, but threshold depends on horizon, prompt, and R; precision can obscure it |
| Closed loop | Amplifies, then saturates in trained models | Can be fast, delayed, partial, or suppressed by temperature and R |
| Random control | randQwen stays low-margin and amplifies slowly | Pretrained Inkling Base is faster than trained Inkling in LOOP; not equivalent to random init |
| Precision | Roundoff floor discussed | FP32 reveals slow Inkling regimes hidden by bfloat16 |
| Recurrence | DET/LAM descriptive, not chaos proof | Same interpretation; RP/PCA included as descriptive diagnostics |

## 2. Models, precision, and experimental grid

**Table 2.** Checkpoints, precision, architecture scale, and principal grids. Exact queue-level settings are in the methods note.

| Model | dtype | layers | hidden | selected R | main grid |
|---|---|---|---|---|---|
| Ouro-1.4B | FP32 | 24 | 2048 | 4 | fine K=32 + ultrafine K=16, T=800; x11 T<=500 K<=8 |
| Ouro-2.6B | FP32 | 48 | 2048 | 4 | fine K=32 + ultrafine K=16, T=800; x11 T<=400 K<=4 |
| Huginn-0125 | FP32 | 8 | 5280 | 4 | fine K=32 + ultrafine K=16, T=800 |
| SenseNova-Loop-9B | FP32 | 32 | 4096 | 2 | fine K=32 + ultrafine K=16, T=800 |
| Inkling-2-Mini | FP32 / bf16 | 24 | 2304 | 3 | FP32 fine K=32 + ultrafine K=16; bf16 matched grid |
| Inkling-2-Mini-Base | FP32 / bf16 | 24 | 2304 | 3 | FP32 fine K=32 + ultrafine K=16; bf16 matched grid |

All models use the same prompt family and perturbation construction. The main fine/ultrafine sweeps use \(T=800\) on spark: \(K=32\) for the fine grids and \(K=16\) for the ultrafine grids. The x11 companion queues use smaller \(K\) and \(T\) because of the 16 GB T4 memory limit; those settings are stated in the methods note and are not mixed silently with the spark runs.

The six tags below are used throughout the figures:

- `ouro14_fp32`: Ouro-1.4B, FP32, native \(R=4\).
- `ouro26_fp32`: Ouro-2.6B, FP32, native \(R=4\).
- `huginn_fp32`: Huginn-0125, FP32, selected \(R=4\).
- `sensenova_fp32`: SenseNova-Loop-9B, FP32, native \(R=2\).
- `inkling_fp32`: Inkling-2-Mini, FP32, native \(R=3\).
- `inkling_base_fp32`: Inkling-2-Mini-Base, FP32, native \(R=3\).

The bfloat16 matched Inkling grid is reported separately as `inkling_bf16` and `inkling_base_bf16`.

## 3. Experimental modes and quantities used in the figures

For each generated step \(t\), let \(z_k(t)\in\mathbb R^V\) be the logits produced from the perturbed prompt and the preceding \(t\) generated inputs, and let \(W\in\mathbb R^{V\times D}\) be the model's input-embedding matrix. Row \(k=0\) is the unperturbed reference; the remaining \(K\) rows use independent Gaussian perturbations. \(T\) is the number of generated steps.

- **AR:** \(x_k(t+1)=W_{\arg\max z_k(t)}\), the greedy discrete-feedback mode.
- **LOOP:** \(p_k(t)=\operatorname{softmax}(z_k(t)/\theta)\) and \(x_k(t+1)=\sum_{v=1}^V p_{k,v}(t)W_v\), the continuous expected-embedding feedback mode. \(R\) is the total number of recurrent passes used to evaluate each token; it is not the number of generated tokens.
- **TF:** every row receives the reference token, \(x_k(t+1)=W_{z_0(t)_{\arg\max}}\).
- **Replay:** every row receives the reference run's saved embedding \(x_0(t+1)\).

The expanded campaign primarily measures AR and LOOP. TF and replay are discussed where the earlier `main.tex` results supply the matched comparison. Temperature \(\theta\) is applied only to the LOOP feedback distribution, not to the argmax used for scoring flips.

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
- **Pass growth \(g_p\):** at a fixed generated step, the median over directions of \(dh_{\mathrm{pass}}(p+1,t)/dh_{\mathrm{pass}}(p,t)\). The reported \(g_0\) or \(g_T\) is the geometric mean of these per-boundary medians at the first or last generated step.
- **Reference margin \(m_t\):** top-1 minus top-2 logit of the unperturbed row. The normalized margin is \(m_t/\theta\), where \(\theta\) is feedback temperature.
- **Finite-scale exponent:** \(\log S/t_S\), where \(t_S\) is the first step reaching \(S\times dh(0)\). This is the same diagnostic used in `main.tex`; it is not an asymptotic Lyapunov exponent.
- **Precision floor / plateau:** a run is floor-flagged when it has window divergence and either no resolved first-step response (\(dh(0)\approx0\)) or an effective radius at most \(10^{-14}\). Identical response signatures across radii flag unresolved plateaus.

Equivalently, for a run of length \(T\ge50\), the direction-level window criterion and its population fraction are

$$
w_k=\mathbf 1\!\left[\max_{\tau=0,\ldots,T-50}\sum_{t=\tau}^{\tau+49}f_k(t)\ge25\right],
\qquad w=\frac1K\sum_{k=1}^K w_k .
$$

Recurrence plots use cosine distance, one global threshold per trajectory giving RR = 0.03, and Theiler = 1. RR is the fraction of valid off-Theiler state pairs inside the threshold. DET is the fraction of recurrence points on diagonal lines of length at least 2; LAM is the fraction on vertical lines of length at least 2. ENTR is the normalized Shannon entropy of diagonal-line lengths, \(L\) is mean diagonal-line length, and TT is mean vertical-line length. These are descriptive statistics, not chaos classifiers.

## 4. Fine radius calibration: finding the transition instead of the saturated corner

**Table 3.** Selected slow, partial, and contrast regimes. `win` is the window-diverged fraction at the run horizon; `first` and `window` are median steps; `floor` marks precision-limited cases.

| Model | r | R | theta | T | K | win | first | window | dh0 | floor |
|---|---|---|---|---|---|---|---|---|---|---|
| Ouro-1.4B | 3e-10 | 4 | 1 | 800 | 16 | 0.81 | 21 | 50 | 0.00066 | 0 |
| Ouro-2.6B | 3e-10 | 4 | 1 | 800 | 16 | 0.81 | 45 | 83 | 0.00103 | 0 |
| Huginn-0125 | 1e-08 | 4 | 1 | 800 | 16 | 0.88 | 12 | 49 | 0.00043 | 0 |
| SenseNova-Loop-9B | 0.001 | 2 | 1 | 800 | 32 | 1.00 | 11 | 49 | 0.01392 | 0 |
| Inkling trained | 0.001 | 3 | 1 | 800 | 32 | 0.47 | 630 | 663 | 0.00019 | 0 |
| Inkling trained | 0.001 | 3 | 1 | 800 | 32 | 0.50 | 657 | 682 | 0.00017 | 0 |
| Inkling Base | 0.001 | 3 | 1 | 800 | 32 | 1.00 | 32 | 68 | 0.00019 | 0 |
| Ouro-1.4B | 0.01 | 4 | 0.25 | 500 | 8 | 0.62 | 231 | 255 | 0.01189 | 0 |
| Ouro-2.6B | 0.001 | 4 | 0.5 | 300 | 2 | 1.00 | 252 | 278 | 0.00085 | 0 |

![AR horizon-resolved divergence](looped_report/figures/final_fine_ar_horizon.png)

**Figure 1.** AR window-diverged fraction versus requested radius at five horizons. Each curve is a prefix of the same \(T=800\) run. The AR transition occupies \(r=0.1\)–\(1\) for Ouro-1.4B, \(r=1\)–\(3\) for Ouro-2.6B, and \(r=30\)–\(100\) for Huginn, with substantial horizon dependence.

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

**Figure 9.** Direction-level ECDF of first-flip time at the selected intermediate radius for each model. Directions that never flip are censored at \(T+1\). A vertical rise means many directions flip at nearly the same step; a curve that never reaches one means some directions never flip.

![Window-completion ECDF](looped_report/figures/final_fine_window_ecdf.png)

**Figure 10.** Direction-level ECDF of sustained-window completion at the same selected radii. Directions without a qualifying window are censored at \(T+1\). The 50-step window imposes a minimum completion time of 49 steps.

![Selected absolute hidden-state response](looped_report/figures/final_fine_selected_dh.png)

**Figure 11.** Absolute readout distance in the selected regimes. LOOP hidden-state separation can be rapid even when token divergence is partial or delayed.

![Selected normalized hidden-state response](looped_report/figures/final_fine_selected_dh_normalized.png)

**Figure 12.** The same curves normalized by \(dh(0)\). Normalization separates the shape of growth from the model-dependent initial response scale.

![Within-token pass amplification](looped_report/figures/final_fine_pass_growth.png)

**Figure 13.** Geometric-mean pass growth across the fine radius grid. Solid lines are \(t=0\); dashed lines are the final token. Strong within-token amplification is not necessary for token divergence in every model.

## 5. Feedback temperature: a second stability axis

The original looped runs used \(\theta=1\). The expanded Ouro and Huginn sweeps vary \(\theta\) from 0.05 to 4 at fixed radius and \(R\). Lower temperature makes the expected embedding closer to a token embedding; higher temperature makes it smoother.

![Temperature and window divergence](looped_report/figures/final_temp_win.png)

**Figure 14.** LOOP window-diverged fraction versus temperature. The response is non-monotonic: both low and high temperature can suppress sustained divergence, while intermediate temperature produces delayed, partial, or fast regimes. Instability occupies a bounded temperature window rather than increasing monotonically with \(\theta\).

![Temperature and first-flip latency](looped_report/figures/final_temp_first.png)

**Figure 15.** Median first-flip latency versus temperature. Ouro-2.6B at \(\theta=0.5\), \(r=0.001\) has median first flip 252 in the x11 \(K=2\) companion run and 111 in the independent Spark \(K=16\) confirmation; both remain slow relative to the \(\theta=1\) regime.

![Temperature and window completion](looped_report/figures/final_temp_window.png)

**Figure 16.** Median sustained-window completion versus temperature. This is the quantity that distinguishes a genuinely slow regime from a fast hidden-state response with delayed token expression.

![Temperature and pass growth](looped_report/figures/final_temp_pass.png)

**Figure 17.** Within-token pass growth at \(t=0\) versus temperature. Temperature changes the feedback geometry, but token-level transitions are not a simple proxy for first-token pass amplification.

![Prompt dependence of temperature regimes](looped_report/figures/final_temp_prompt_heatmap.png)

**Figure 18.** Window-divergence heatmaps over prompts 0–4 and temperature at fixed radius. The same temperature can be stable, partially divergent, or saturated depending on the prompt. For example, at Ouro-2.6B \(r=0.001\), \(\theta=0.25\) diverges on prompts 0, 3, and 4 but not on prompts 1 and 2; \(\theta=0.05\) diverges only on prompt 3. High-temperature suppression at \(\theta=2,4\) is consistent across prompts.

![Seed-to-seed variability](looped_report/figures/final_temp_seed_scatter.png)

**Figure 19.** Seed-7101 result versus seeds 7102 and 7103 at selected slow-regime and suppression-boundary cells. Departures from the diagonal quantify variability that a single seed hides. The high-temperature \(\theta=2\) suppression replicates across the tested seeds and prompts, while intermediate boundary cells remain variable.

![Temperature and loop-count interaction](looped_report/figures/final_temp_R_interaction.png)

**Figure 19b.** Temperature response at \(R=2\) versus the main \(R=4\) setting. Loop depth and temperature are not independent stability controls: Ouro-2.6B at \(r=0.01\) is only partially divergent at \(R=2,\theta=0.5\) but saturated at \(R=4\), while Ouro-1.4B at \(r=0.001\) has an intermediate-temperature partial regime at \(R=2\) that is absent at \(R=4\).

![Seeded random-initialization controls](looped_report/figures/final_rand_init_compare.png)

**Figure 19c.** Seeded random-initialization controls at the same selected cells. Random weights change the output distribution and internal dynamics together, so this is a control rather than a clean training ablation. The Ouro-1.4B controls diverge quickly even where trained weights produce slow or partial regimes; Ouro-2.6B is more variable and uses the reduced \(T=200,K=2\) retry. The earlier `main.tex` random-control behavior is therefore not universal across architectures.

![Higher-direction temperature confirmation](looped_report/figures/final_temp_confirm.png)

**Figure 19d.** Independent Spark confirmation with \(K=16\), compared with the x11 companion runs at the same \(T=400\) prefix. The main divergence fractions replicate, including high-temperature suppression, so the broad temperature windows are not small-\(K\) artifacts.

![Temperature latency replication](looped_report/figures/final_temp_confirm_latency.png)

**Figure 19e.** First-flip latency for the same confirmed cells. Only cells with finite latency in both runs are shown; missing points are not converted to zero. Latency is more direction-count-sensitive than the final divergence fraction: Ouro-2.6B at \(\theta=0.5,r=0.001\) has median first flip 252 in the \(K=2\) x11 run and 111 in the \(K=16\) Spark run.

![Horizon-resolved temperature transitions](looped_report/figures/final_temp_horizon.png)

**Figure 19f.** Horizon-resolved temperature transitions at \(r=0.01\) for Ouro-1.4B and \(r=0.001\) for Ouro-2.6B. A cell that looks stable at one horizon can be partially divergent at a longer horizon.

![Temperature, margin, and feedback gain](looped_report/figures/final_temp_margin_geometry.png)

**Figure 19g.** Direct test of the earlier margin-regulation argument across temperature. At high \(\theta\), the reference margin divided by temperature is small, yet hidden-state amplification collapses and token divergence disappears. Low normalized margin is therefore not sufficient for instability; the gain and geometry of the expected-embedding feedback also matter.

![Huginn temperature control](looped_report/figures/final_huginn_temp.png)

**Figure 19h.** The same temperature control in Huginn-0125. Huginn reproduces the bounded instability window: low temperature is stable, intermediate temperature saturates token divergence, and \(\theta=2,4\) suppress divergence at all three radii. At \(\theta=2,r=0.1\), hidden-state amplification remains about \(10^2\) despite zero sustained token divergence. The high-temperature suppression therefore generalizes beyond Ouro, although the transition location and latency are architecture-specific.

![Prompt dependence at R=2](looped_report/figures/final_temp_R2_prompts.png)

**Figure 19i.** Prompt dependence of the Ouro temperature response at \(R=2\). At Ouro-1.4B \(r=0.01\), prompt 1 is saturated over \(\theta=0.1\)–\(0.5\) while prompt 0 diverges only at \(\theta=1\). At Ouro-2.6B \(r=0.001\), prompts 1 and 2 diverge at temperatures where prompt 0 remains stable. Loop count therefore changes not only the divergence fraction but which prompt is unstable.

![Random-weight seed replication](looped_report/figures/final_rand_init_seed.png)

**Figure 19j.** Random-weight seed replication at selected cells, LOOP mode. Trained weights are shown alongside three independent random initializations. The Ouro-2.6B random controls use the reduced \(T=200,K=2\) setting, so this figure tests robustness of the qualitative control rather than precise latency. Ouro-1.4B random initializations remain highly divergent at \(\theta=2\) even though trained weights suppress divergence there, while Ouro-2.6B random LOOP controls remain stable at the selected cells. Random-control behavior is therefore strongly checkpoint-specific.

## 6. Radius × loop count: recurrence depth as a control parameter

![Radius × R phase maps](looped_report/figures/final_rR_phase_maps.png)

**Figure 20.** Window-diverged fraction over radius and loop count for Ouro-1.4B, Ouro-2.6B, and Huginn. Rows are \(R\); columns are \(r\). Ouro shows a direct low-\(R\) to high-\(R\) transition, while Huginn is strongly non-monotonic: at fixed \(r=0.1\), LOOP is stable at \(R=2\), fully divergent at \(R=4\), stable again at \(R=8\), and divergent at \(R=16\).

![Radius × R latency maps](looped_report/figures/final_rR_latency_maps.png)

**Figure 21.** Median window-completion step over the same grid. Blank or unreachable cells indicate no qualifying window within the run horizon.

![Divergence versus R at fixed radius](looped_report/figures/final_rR_lines.png)

**Figure 22.** Line-plot view of the phase maps. Non-monotonic behavior is visible in Ouro-1.4B AR and, more strikingly, in Huginn LOOP, so loop depth cannot be treated as a simple monotonic instability dial.

![Pass growth over radius and R](looped_report/figures/final_rR_pass_growth.png)

**Figure 23.** Within-token pass growth over the same grid. The \(R=2\) and \(R=4\) regimes can have very different amplification even when their token-level divergence fractions are similar.

![Hidden-state gain over radius and R](looped_report/figures/final_rR_hidden_gain.png)

**Figure 23b.** End-to-end hidden-state amplification over the same grid. In Huginn LOOP, the stable \(R=8\) regime has much less hidden-state gain than \(R=4\), but gain generally remains above one. Sustained token divergence therefore resets even while hidden states continue to separate; hidden-state amplification alone is not a sufficient token-instability criterion.

![Ouro exit diagnostics](looped_report/figures/final_rR_exit.png)

**Figure 24.** Mean expected exit-pass index for Ouro. The total pass count is forced in these runs, so the exit distribution is a diagnostic of internal stopping behavior, not actual variable-length decoding.

## 7. Inkling trained versus Base: matched controls

The Base checkpoint is a pretrained base model, not a random initialization. The matched bfloat16 grid holds architecture, radius, \(R\), prompt, direction count, and horizon fixed. The FP32 fine/ultrafine grid provides a second comparison with the numerical floor removed.

![Matched bfloat16 window-divergence maps](looped_report/figures/final_match_win_phase.png)

**Figure 25.** Matched Inkling trained/Base window-divergence maps in bfloat16. The \(r=0\) column is the direct numerical-floor comparison; divergence there is floor-flagged and must not be read as a finite-radius threshold.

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

![Zero-radius bfloat16 floor](looped_report/figures/final_inkling_zero_radius_floor.png)

**Figure 31b.** The bfloat16 matched grid diverges even at exactly \(r=0\), with nonzero initial readout separation. These zero-radius runs are floor-flagged and are not evidence of finite-radius sensitivity. The FP32 \(r=0.001\) runs provide a resolved perturbation scale for the trained/Base comparison.

![Zero-radius floor across R and prompt](looped_report/figures/final_match_zero_radius_maps.png)

**Figure 31c.** Zero-radius bfloat16 window-divergence maps over loop count and prompt. The effect is pervasive rather than isolated to one checkpoint or prompt, which is why the \(r=0\) column is excluded from finite-radius threshold claims.

![Inkling FP32 horizon-resolved comparison](looped_report/figures/final_inkling_fp32_horizon.png)

**Figure 32.** FP32 trained/Base comparison over the fine and ultrafine grids. Trained Inkling has slow partial AR and LOOP divergence; Base LOOP is fast and saturated at the smallest tested radii.

![Inkling FP32 latency comparison](looped_report/figures/final_inkling_fp32_latency.png)

**Figure 33.** FP32 trained/Base latency over the fine/ultrafine grids. At \(r=0.001\), trained Inkling LOOP has median first flip 630 and median window completion 663; trained AR has median first flip 657 and window completion 682. Base LOOP at the same radius has median first flip 32 and window completion 68.

![Inkling FP32 seed replication](looped_report/figures/final_inkling_seed_replication.png)

**Figure 33b.** Seed replication at the resolved Inkling FP32 \(r=0.001\) regime. The trained checkpoint's slow partial AR/LOOP divergence and latency replicate almost exactly across seeds 7101–7103. Base LOOP remains saturated with median first flip 32, while Base AR remains stable.

**Table 4.** Matched bfloat16 Inkling trained/Base results at \(R=3\), prompt 0. `g0` and `gT` are first- and last-token geometric-mean pass growth; `unique` is the number of distinct reference top-1 tokens. The \(r=0\) rows are numerical-floor controls, not finite-radius thresholds.

| Checkpoint | r | mode | win | first | window | g0 | gT | DET | unique |
|---|---|---|---|---|---|---|---|---|---|
| trained | 0 | AR | 1.00 | 142 | 167 | 1.585 | 1.402 | 0.433 | 177 |
| trained | 0 | LOOP | 1.00 | 121 | 175 | 1.310 | 1.416 | 0.444 | 179 |
| trained | 10 | AR | 1.00 | 99 | 124 | 0.939 | 1.456 | 0.450 | 171 |
| trained | 10 | LOOP | 1.00 | 96 | 175 | 1.133 | 1.445 | 0.445 | 183 |
| trained | 30 | AR | 0.94 | 99 | 124 | 0.863 | 1.377 | 0.462 | 173 |
| trained | 30 | LOOP | 1.00 | 93 | 173.5 | 0.962 | 1.411 | 0.475 | 178 |
| trained | 100 | AR | 1.00 | 94 | 118.5 | 0.974 | 1.409 | 0.426 | 177 |
| trained | 100 | LOOP | 1.00 | 67 | 92.5 | 1.061 | 1.418 | 0.454 | 174 |
| Base | 0 | AR | 0.88 | 39 | 63 | 1.487 | 1.435 | 0.494 | 181 |
| Base | 0 | LOOP | 1.00 | 5 | 49 | 1.527 | 1.429 | 0.481 | 166 |
| Base | 10 | AR | 1.00 | 65 | 89.5 | 1.422 | 1.456 | 0.441 | 193 |
| Base | 10 | LOOP | 1.00 | 2 | 49 | 1.487 | 1.443 | 0.515 | 106 |
| Base | 30 | AR | 0.94 | 39 | 78 | 1.280 | 1.495 | 0.501 | 181 |
| Base | 30 | LOOP | 1.00 | 2 | 49 | 1.378 | 1.380 | 0.465 | 162 |
| Base | 100 | AR | 1.00 | 14 | 59.5 | 1.126 | 1.447 | 0.548 | 164 |
| Base | 100 | LOOP | 1.00 | 2 | 49 | 1.173 | 1.403 | 0.480 | 164 |

## 8. Prompt replication of the radius threshold

![Prompt replication of radius calibration](looped_report/figures/final_mp_radius_prompts.png)

**Figure 34.** Window-divergence fraction at each run's horizon versus radius for prompts 0–4. Spark prompts use \(T=800\); the x11 Ouro-2.6B prompt-3/4 retry uses \(T=200,K=2\) and is interpreted cautiously. The AR threshold moves with prompt, and the LOOP ultrafine transition is also prompt-dependent.

**Table 5.** Prompt dependence at selected temperature/radius cells. Entries are window-diverged fractions at \(T=400\); a dash means no run was available.

| Model | theta | r | p0 | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|---|
| Ouro-1.4B | 0.05 | 0.1 | 0.62 | 1.00 | 1.00 | 0.88 | 1.00 |
| Ouro-1.4B | 0.1 | 0.01 | 0.00 | 1.00 | 0.88 | 1.00 | 1.00 |
| Ouro-1.4B | 0.25 | 0.01 | 0.50 | 1.00 | 1.00 | 0.88 | 0.88 |
| Ouro-1.4B | 2 | 0.1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Ouro-2.6B | 0.5 | 0.001 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| Ouro-2.6B | 1 | 0.001 | 1.00 | 0.00 | 1.00 | 1.00 | 0.50 |
| Ouro-2.6B | 0.25 | 0.01 | 1.00 | 0.00 | 0.00 | 0.50 | 1.00 |
| Ouro-2.6B | 2 | 0.001 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## 9. Margin regulation and finite-scale growth: direct comparison with `main.tex`

![Margin regulation](looped_report/figures/final_margin_regulation.png)

**Figure 35.** Reference margin \(m_t/\theta\) and median \(dh(t)\) for selected slow regimes. The fraction of steps with \(m_t/\theta<1\) is printed in each panel. This is the direct looped-model counterpart of the margin-regulation argument in `main.tex`.

The earlier manuscript found that trained models saturate when the reference margin becomes large relative to temperature. The new figures support that mechanism in selected \(\theta=1\) slow regimes, but they also reveal its limit: at high feedback temperature, \(m_t/\theta\) is small while hidden-state amplification collapses and token divergence disappears. **Low normalized margin is therefore not sufficient for instability.** Temperature changes both the margin scale and the gain/geometry of the expected-embedding feedback; the non-monotonic temperature response indicates that both effects matter. The random-initialization controls strengthen the geometry interpretation: at \(\theta=2\), random Ouro-1.4B weights remain highly divergent even though trained weights suppress divergence. High-temperature stabilization is therefore a property of the learned system, not an automatic consequence of smoothing the feedback distribution.

![Finite-scale growth](looped_report/figures/final_fsle.png)

**Figure 36.** Finite-scale exponent \(\log S/t_S\) for selected LOOP runs. This uses the same definition as `main.tex`. A downward slope indicates slowing growth before saturation; it is not an asymptotic Lyapunov estimate.

## 10. Recurrence and phase portraits

![Ouro LOOP recurrence across R](looped_report/figures/final_rp_ouro_loop_R.png)

**Figure 37.** LOOP readout recurrence plots across loop count at fixed low radius for Ouro-1.4B and Ouro-2.6B. The gallery includes stable and saturated regimes rather than selecting only an intermediate fraction.

![Ouro AR/LOOP phase portraits](looped_report/figures/final_pca_ouro_ar_loop.png)

**Figure 38.** Two-dimensional PCA projections of reference readout states. These are visual summaries, not reconstructed attractors.

![Huginn LOOP recurrence across R](looped_report/figures/final_rp_huginn_loop_R.png)

**Figure 39.** Huginn LOOP readout recurrence plots across loop count at \(r=0.1\). The \(R=4\) and \(R=16\) divergent regimes are separated by a stable \(R=8\) regime.

![Huginn AR/LOOP phase portraits](looped_report/figures/final_pca_huginn_ar_loop.png)

**Figure 40.** Huginn reference readout phase portraits for AR and LOOP across loop count.

![Matched Inkling recurrence](looped_report/figures/final_rp_inkling_trained_base.png)

**Figure 41.** Matched trained/Base Inkling LOOP recurrence plots at \(r=0,30,100\), \(R=3\).

![Matched Inkling phase portraits](looped_report/figures/final_pca_inkling_trained_base.png)

**Figure 42.** Matched trained/Base phase portraits with color encoding time.

**Table 6.** Descriptive recurrence and token-loop diagnostics for selected LOOP runs. These statistics are not chaos classifiers.

| Run | DET | LAM | ENTR | L mean | TT | token loop |
|---|---|---|---|---|---|---|
| Ouro-1.4B | 0.450 | 0.308 | 0.503 | 2.87 | 2.34 | 0/- |
| Ouro-2.6B | 0.864 | 0.006 | 0.816 | 9.95 | 2.00 | 1/51 |
| Huginn-0125 | 0.977 | 0.000 | 0.584 | 15.90 | 0.00 | 1/6 |
| Inkling trained | 0.475 | 0.370 | 0.443 | 2.69 | 2.48 | 0/- |
| Inkling Base | 0.465 | 0.374 | 0.427 | 2.61 | 2.40 | 0/- |

## 11. What is established, and what is not

**Established by the expanded data:**

- AR divergence is threshold-like, but the threshold depends on horizon, prompt, and recurrence depth; precision can obscure its location.
- TF and replay remain strong controls: in the original main runs they removed sustained token divergence even when hidden states separated.
- Closed-loop feedback is a genuine instability mechanism, but it is not always fast or saturated. Temperature and \(R\) provide controllable slow regimes.
- Instability occupies a bounded temperature window in Ouro and Huginn. In Ouro, high temperature suppresses divergence even when \(m_t/\theta<1\), so normalized margin alone is not a sufficient stability criterion.
- Hidden-state amplification is also not sufficient for sustained token divergence: Huginn's stable \(R=8\) LOOP regime still has hidden-state gain above one.
- FP32 can reveal dynamics hidden by the bfloat16 floor, especially in Inkling.
- The pretrained Inkling Base checkpoint is not equivalent to a random initialization and is not uniformly more stable than the trained checkpoint.
- Seeded random-initialization controls do not reproduce one universal random-control regime. Ouro-1.4B random weights remain divergent at \(\theta=2\), while Ouro-2.6B random LOOP controls remain stable at the selected cells; the behavior is strongly checkpoint-specific.
- Prompt, seed, and direction-count variability are large enough that single-run intermediate fractions and latencies must be interpreted cautiously. Independent \(K=16\) Spark runs reproduce the broad Ouro temperature windows, but first-flip latency can shift substantially with \(K\).

**Not established:**

- No positive asymptotic Lyapunov exponent is measured.
- No operator-level Jacobian or spectral-norm analysis is performed for the looped models. Pass growth is an end-to-end perturbation measurement, not a block Jacobian.
- High DET, LAM, token periodicity, or PCA loops are not treated as proof of chaos.
- The requested radius is not assumed to equal the effective radius after dtype casting.
- A fit or threshold on one prompt is not promoted to a universal law.
- Random-initialization controls from the first campaign are not used as a substitute for the pretrained Base checkpoint.

## 12. Bottom line

The first looped report answered “does closed-loop feedback amplify?” The expanded campaign answers the more useful question: **under what conditions is the amplification slow, partial, or absent?** The answer is a control landscape rather than a single critical radius. Recurrence depth, feedback temperature, precision, prompt, and checkpoint choice all move the system between regimes. Two results especially qualify a simple instability picture: Huginn LOOP is non-monotonic in loop count, and Ouro's high-temperature suppression occurs despite low normalized logit margin while Huginn shares the high-temperature suppression. Random-initialization controls show that this stabilization is training-dependent: random Ouro-1.4B weights remain divergent at the same high temperature. The most important new result is that the interesting dynamics often live just below the saturated corner, and that bfloat16, a short horizon, or a single prompt can hide them entirely.

## 13. Reproducibility and data delivery

- Master analysis table: `results/looped_expanded/analysis/expanded_summary.csv`.
- Figure suite: `results/looped_expanded/final_figures/`.
- Exact recipes and queue conventions: `looped_expanded_methods.md`.
- Report source: `scripts/looped/final_report_template.md` with `assemble_final_report.py`.
- Final PDF: `looped_report/looped_report.pdf`.
- Compact analysis bundle: `looped_report/looped_expanded_analysis_bundle.zip` (summary CSV, final figures, methods, report source, and analysis/build scripts; raw NPZ runs remain under `results/looped_expanded/`).

The root `unified.md` and `unified.pdf` are not modified by this report. Every plotted run records its model tag, mode, radius, loop count, prompt, temperature, seed, horizon, direction count, dtype, and source path in the analysis table or its companion metadata.
