# Looped language models II: recurrence, periodicity, and silent state drift

**Expanded dynamics study with exact long-horizon continuation**

Generated 2026-12-23 09:05 UTC. This report is the figure-first continuation of the earlier looped-model campaign. It is separate from `unified.md` / `unified.pdf`. The focus is on mechanism: how recurrence depth, feedback temperature, precision, and post-training change the geometry of generation.

## Executive summary

- **Recurrence depth is a bifurcation parameter.** Ouro-1.4B enters a periodic token/state regime at $R=8$; the observed period changes from 6 at $N_{\mathrm{gen}}=600$ to 12 at $N_{\mathrm{gen}}=800$, so it is not yet a demonstrated fixed attractor. Huginn is stable at $R=2$, divergent at $R=4$, stable again at $R=8$, and divergent at $R=16$.
- **Continuous feedback organizes the perturbation subspace.** At Ouro-1.4B $R=2$, LOOP concentrates variance into about two effective directions and aligns successive perturbations; AR remains high-dimensional and unaligned. LOOP norm growth peaks near $1.4\times10^4$ at $R=5$, before the subspace broadens again at $R=8$.
- **Token stability is not state stability.** Huginn $R=8$ has no sustained token divergence but about $5\times$ hidden-state amplification. Trained Inkling LOOP fixes its argmax after step 638; its response remains elevated and rises again late, reaching roughly $5\times10^5$ by step 3200.
- **Recurrence amplifies in specific layers.** Dense layer probes show strong middle-layer pass-to-pass gain in post-trained Inkling, while Base is close to neutral.
- **Large feedback temperature produces a degenerate token fixed point in trained Ouro.** Ouro-1.4B repeats EOS and Ouro-2.6B repeats a short word fragment, while random Ouro-1.4B initializations remain diffuse at the same temperature. The stabilization is learned rather than generic.
- **Inkling Base is a pretrained looped checkpoint released before post-training, not a random initialization.** It diverges earlier in LOOP than the post-trained checkpoint; this is a latency result, not an inference-speed result.
- **The bfloat16 $r=0$ Inkling divergence is a numerical-floor artifact.** Finite-radius claims use resolved FP32 perturbations and explicit floor controls.

The central result is that **token stability and state stability are different objects**. A looped model can emit a fixed token or a short periodic token cycle while its hidden state continues to drift or amplify. Conversely, a trajectory can look closed in a low-dimensional projection without having reached a fixed point.

## 1. Definitions and controls

Let $E\in\mathbb R^{P\times d}$ be the prompt embedding matrix and let $\Phi:\mathcal V\to\mathbb R^d$ be the token-embedding map. For perturbation direction $k$,

$$
U_k\sim\mathcal N(0,I_{Pd}),\qquad \widetilde U_k=r\frac{U_k}{\lVert U_k\rVert_2},\qquad E_k=E+\widetilde U_k .
$$

Here $r$ is the total L2 norm over the prompt embedding matrix. After casting, 97% of nonzero runs have $r_{\mathrm{eff}}/r$ within 1%; the exceptions are ultrafine floor cases, which are flagged and excluded from threshold claims. Figures therefore use $r$, not a separate "requested radius".

At generated-token step $t$, row $k$ produces logits $z_t^{(k)}$. The modes are:

- **AR:** $x_k(t+1)=\Phi(\arg\max_v z_t^{(k)}(v))$.
- **LOOP:** $p_t^{(k)}=\operatorname{softmax}(z_t^{(k)}/T)$ and $x_k(t+1)=\sum_v p_t^{(k)}(v)\Phi(v)$, with feedback temperature $T$.
- **TF:** every row receives the reference argmax token.
- **Replay:** every row receives the reference run's saved embedding.

$R$ is the number of recurrent passes used to evaluate one token; it is not the generation horizon. The horizon is $N_{\mathrm{gen}}$, and $t$ is the generated-token index.

A top-1 flip is $f_k(t)=\mathbf 1[\arg\max z_t^{(k)}\ne\arg\max z_t^{(0)}]$. The main token-level criterion is

$$
w_k=\mathbf 1\!\left[\max_{\tau=0,\ldots,N_{\mathrm{gen}}-50}\sum_{t=\tau}^{\tau+49}f_k(t)\ge25\right],
\qquad w=\frac1K\sum_{k=1}^K w_k .
$$

The hidden-state response is

$$
a_t=\frac{\operatorname{median}_k\lVert\delta h_L^{(k)}(t)\rVert_2}
{\operatorname{median}_k\lVert\delta h_L^{(k)}(1)\rVert_2},
$$

where $\delta h_L^{(k)}(t)=h_L^{(k)}(t)-h_L^{(0)}(t)$. Thus $a_t=1$ is the neutral reference, $a_t>1$ is amplification, and $a_t<1$ is contraction. Pass gain is $g_p(t)=\operatorname{median}_k dh_{\mathrm{pass}}^{(k)}(p+1,t)/dh_{\mathrm{pass}}^{(k)}(p,t)$.

The reference margin is $m_t=z_t^{(1)}-z_t^{(2)}$. Following `main.tex`, temperature is denoted $T$ and the normalized margin is $m_t/T$.

### Controls

- Row 0 is always the unperturbed reference.
- The bfloat16 Inkling matched grid contains $r=0$ runs. These diverge with nonzero initial readout separation and are treated as numerical-floor artifacts, not finite-radius sensitivity.
- Random-initialization controls change both the weights and the output distribution; they are not a clean post-training ablation.
- Inkling-2-Mini-Base is the pretrained looped transformer released **before post-training**, not a random initialization.
- Prompt, seed, and direction-count replication are used to check robustness, but the main figures focus on effects that replicate or have a clear mechanistic signature.

## 2. AR divergence is a threshold crossing

![AR threshold](looped_report/figures/deep_ar_threshold.png)

**Figure 1.** Greedy AR window divergence versus $r$ at five prefixes of the same $N_{\mathrm{gen}}=800$ run. The threshold moves with horizon and checkpoint, but the transition is sharp once enough tokens are generated. This agrees with the threshold-crossing picture in `main.tex`.

The practical implication is that a single "critical radius" is not a model property. The useful object is a horizon-dependent threshold curve.

## 3. Recurrence depth creates periodic token regimes and silent state drift

The clearest new result comes from holding $r$ and prompt 0 fixed and sweeping $R$. AR trajectories tend to form closed loops in a pooled PCA projection. LOOP trajectories at small $R$ often drift along an open curve, even when the emitted token is constant. At larger $R$, some models lock onto short periodic token cycles.

![Ouro-1.4B phase geometry](looped_report/figures/deep_phase_ouro14_fp32.png)

**Figure 2.** Ouro-1.4B at $r=0.001$. Rows are AR and LOOP; columns are $R$. All panels use the same pooled PCA basis and axis limits. At $R=8$, both modes enter a periodic token/state regime. The short $N_{\mathrm{gen}}=600$ run has period 6, while the $N_{\mathrm{gen}}=800$ run has period 12, so the data show a recurrent regime but not yet a fixed attractor. At small $R$, LOOP has a stable argmax but an open state trajectory.

![Ouro-2.6B phase geometry](looped_report/figures/deep_phase_ouro26_fp32.png)

**Figure 3.** Ouro-2.6B at $r=0.001$. The same pooling makes the AR/LOOP difference explicit: AR closes quickly, whereas LOOP can retain an open, drifting state trajectory.

![Huginn phase geometry](looped_report/figures/deep_phase_huginn_fp32.png)

**Figure 4.** Huginn-0125 at $r=0.1$. LOOP is stable at $R=2$, divergent at $R=4$, stable again at $R=8$, and divergent at $R=16$. The $R=8$ trajectory is almost one-dimensional in the pooled PCA projection.

![Token versus state across R](looped_report/figures/deep_R_token_vs_state.png)

**Figure 5.** Token divergence and hidden-state amplification versus $R$. Solid lines are window-diverged fractions; dashed lines are $a_{N_{\mathrm{gen}}}$. The dotted line marks $a_t=1$. Huginn $R=8$ is the cleanest dissociation: no sustained token divergence, but about five-fold hidden-state amplification.

![LOOP response across R](looped_report/figures/deep_R_response_curves.png)

**Figure 5b.** Full LOOP response curves for the same $R$ values. The divergence-free Huginn $R=8$ trajectory still separates in hidden state, while the divergent $R=4$ and $R=16$ trajectories amplify much more.

![Periodicity across R](looped_report/figures/deep_R_period.png)

**Figure 6.** Token-period match score versus $R$. A score of one means the second half of the token stream repeats exactly with the reported period. Ouro-1.4B $R=8$ is periodic, but the observed period changes with horizon; Huginn LOOP has a fixed argmax at $R=8$ and $R=16$ even though its state trajectory remains open.

![Trajectory closure across R](looped_report/figures/deep_R_closure.png)

**Figure 7.** Net displacement divided by path length in the pooled PCA basis. Small values indicate a closed or recurring trajectory. LOOP closure is non-monotonic in $R$, so recurrence depth is not a simple monotonic instability dial.

![Long-horizon recurrence-depth transition](looped_report/figures/deep_R_transition.png)

**Figure 7b.** Long-horizon Ouro-1.4B response around the prompt-0 $R=8$ regime. The $R=6$–$9$ comparison uses a common $N_{\mathrm{gen}}=800$ prefix. The $R=8$ LOOP period changes from 6 in the shorter run to 12 here, so the correct conclusion is a recurrent regime, not a proven fixed attractor.

![Return maps and recurrence](looped_report/figures/deep_return_maps.png)

**Figure 8.** Return maps and recurrence plots for three representative LOOP runs. Ouro-1.4B $R=2$ shows slow near-identity drift; Ouro-1.4B $R=8$ shows a compact periodic regime; Huginn $R=8$ shows a one-dimensional drifting manifold. The methods are deliberately complementary: PCA geometry, lagged return maps, token periodicity, and RQA.

![Perturbation subspace](looped_report/figures/deep_perturbation_subspace.png)

**Figure 8b.** Dimensionality and alignment of the perturbation subspace for Ouro-1.4B across $R$ on prompt 0. LOOP concentrates perturbation variance into a few effective directions at small $R$, aligns successive perturbations, and peaks near $1.4\times10^4$ median norm growth at $R=5$. AR remains high-dimensional and nearly unaligned until $R=8$, where its subspace also collapses. The low-$R$ LOOP alignment replicates on prompts 1–4, but the dramatic $R=8$ norm growth and AR subspace collapse are prompt-specific.

| Model | R | token win | state amp | period | period score | closure |
|---|---|---|---|---|---|---|
| Ouro-1.4B | 1 | 0.00 | 287.8 | 1 | 1.00 | 0.108 |
| Ouro-1.4B | 2 | 0.00 | 26.7 | 1 | 1.00 | 0.208 |
| Ouro-1.4B | 4 | 1.00 | 3611.8 | 2 | 1.00 | 0.001 |
| Ouro-1.4B | 8 | 1.00 | 8985.8 | 6 | 1.00 | 0.008 |
| Ouro-2.6B | 1 | 0.00 | 1.5 | 1 | 1.00 | 0.503 |
| Ouro-2.6B | 2 | 0.00 | 0.7 | 1 | 1.00 | 0.269 |
| Ouro-2.6B | 4 | 1.00 | 17925.8 | 26 | 0.12 | 0.003 |
| Ouro-2.6B | 8 | 1.00 | 24461.7 | 30 | 0.04 | 0.002 |
| Huginn-0125 | 1 | 0.00 | 0.8 | 1 | 1.00 | 0.194 |
| Huginn-0125 | 2 | 0.00 | 1.2 | 1 | 1.00 | 0.262 |
| Huginn-0125 | 4 | 0.88 | 7635.5 | 5 | 1.00 | 0.004 |
| Huginn-0125 | 8 | 0.00 | 15.5 | 1 | 1.00 | 0.245 |

| R=8 run | mode | p0 | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|
| Ouro-1.4B | AR | - | 0.00 | 0.00 | 0.00 | 0.00 |
| Ouro-1.4B | LOOP | - | 1.00 | 0.00 | 1.00 | 0.50 |
| Ouro-2.6B | AR | 0.00 | - | - | - | - |
| Ouro-2.6B | LOOP | 1.00 | - | - | - | - |

The $R=8$ periodic regime is not universal across prompts: on prompts 1–4, Ouro-1.4B LOOP ranges from no sustained token divergence to full divergence, and AR does not reproduce the prompt-0 divergence. The mechanism is therefore a prompt-conditioned bifurcation, not an architecture-wide law.

The scientific interpretation is not "high DET means chaos." It is narrower and more useful: **$R$ controls whether the continuous feedback trajectory closes, drifts, or becomes periodic, and those regimes need not coincide with token-level divergence.**

## 4. Where recurrence amplifies the perturbation

![Dense Inkling layer localization](looped_report/figures/deep_layer_loc_inkling.png)

**Figure 9.** Dense all-layer Inkling LOOP pass-to-pass gain at token 1. Post-trained Inkling has strong amplification through the middle layers; Base is close to neutral. This is a mechanistic difference, not an inference-speed comparison.

![Ouro-1.4B layer gain](looped_report/figures/deep_layer_loc_ouro14_fp32.png)

**Figure 10.** Ouro-1.4B pass-to-pass gain by physical layer for several $R$. The dashed line is $g_p=1$. Changing $R$ changes where in the network the recurrent passes amplify or contract.

![Ouro-2.6B layer gain](looped_report/figures/deep_layer_loc_ouro26_fp32.png)

**Figure 11.** Ouro-2.6B layer-resolved pass gain. The layer profile explains why two values of $R$ can produce similar final token fractions but very different hidden-state responses.

![Huginn layer gain](looped_report/figures/deep_layer_loc_huginn_fp32.png)

**Figure 12.** Huginn layer-resolved pass gain. Within-token pass gains remain close to one across $R$, so the large non-monotonic token response is not explained by a large single-pass amplification. It is a collective recurrence effect.

## 5. Long-horizon Inkling: a fixed token is not a fixed state

The Inkling runs were extended with exact KV/recurrent-cache continuation. A 100-step segment plus a resumed 100-step segment was verified bit-for-bit against an uninterrupted 200-step run for hidden states, logits, tokens, flips, margins, and pass responses.

![Long Inkling continuation](looped_report/figures/deep_long_inkling.png)

**Figure 13.** Exact continuation to $N_{\mathrm{gen}}=3200$. The vertical dotted line marks the 800-step continuation boundary. In trained Inkling LOOP, the argmax token becomes fixed after step 638, but the hidden-state response remains elevated and increases again after step 1600, reaching roughly $5\times10^5$ at step 3200. Token entropy can also spike later while the argmax remains fixed, producing a high-entropy but token-degenerate state.

| Run | last token change | constant suffix | a(800) | a(1600) | a(3200) | late log-slope | period |
|---|---|---|---|---|---|---|---|
| Inkling trained AR | 3199 | 0 | 658691.8 | 685429.9 | 946856.2 | 0.504 | 46 |
| Inkling trained LOOP | 638 | 2561 | 429307.9 | 447155.6 | 492854.3 | 0.296 | 1 |
| Inkling Base AR | 3199 | 0 | 5.3 | 153.1 | 62.2 | 1.372 | 35 |
| Inkling Base LOOP | 2799 | 0 | 953717.6 | 836094.8 | 727739.3 | -0.020 | 57 |

**Table 6.** Trained Inkling LOOP recurrence-depth sweep at $r=0.001$.

| R | token win | state amp | period | period score |
|---|---|---|---|---|
| 1 | 1.00 | 242423.7 | 60 | 0.770 |
| 2 | 1.00 | 530535.1 | 6 | 0.988 |
| 3 | 0.50 | 456773.8 | 9 | 0.946 |
| 4 | 1.00 | 335182.1 | 56 | 0.993 |
| 5 | 0.62 | 640649.0 | 10 | 1.000 |
| 6 | 0.00 | 26141.9 | 19 | 1.000 |

Token divergence falls at $R=5,6$ while hidden-state amplification remains high.

This is the strongest qualification to the earlier saturation picture: **high margin and a fixed argmax stabilize the emitted token, but they do not imply a fixed or contracting hidden state.** The response remains orders of magnitude above baseline long after the token stream becomes periodic, and it rises again late in the continued trajectory.

## 6. Growth laws before saturation

![Normalized response and power-law fits](looped_report/figures/deep_powerlaws.png)

**Figure 14.** Normalized response $a_t$ on log-log axes. LOOP growth in Ouro, Huginn, and SenseNova is approximately power-law-like over a finite pre-saturation interval; the fitted exponent is a finite-window descriptor, not a Lyapunov exponent. Inkling is shown over the full continued horizon when available.

The useful question is not whether every curve can be fit by a power law. It is whether the pre-saturation exponent changes with $R$, post-training, or feedback temperature. The current evidence supports a broad power-law-like regime in several trained models, but not a universal exponent.

## 7. High feedback temperature: degenerate token fixed points, not generic "garbage"

![High-temperature geometry](looped_report/figures/deep_temp_geometry.png)

**Figure 15.** End-of-run token entropy, EOS fraction, periodicity, normalized margin, state speed, and PCA participation ratio versus feedback temperature $T$. In trained Ouro, large $T$ drives the argmax to a fixed token: EOS in Ouro-1.4B and a repeated word fragment in Ouro-2.6B. The predictive distribution can remain high-entropy while the emitted token is degenerate.

![Trained versus random at high temperature](looped_report/figures/deep_temp_trained_random.png)

**Figure 16.** At $T=2$, $r=0.1$, and prompt 0, trained Ouro-1.4B ends on EOS, while random initializations remain diffuse and do not collapse to EOS. High-temperature stabilization is therefore a property of the learned system, not an automatic consequence of smoothing the feedback distribution.

| Model | T | end behavior | end entropy | end EOS fraction |
|---|---|---|---|---|
| Ouro-1.4B | 0.5 | structured repetitive list | 0.001 | 0.00 |
| Ouro-1.4B | 1 | repeated phrase / token | 0.018 | 0.02 |
| Ouro-1.4B | 2 | repeated `<|endoftext|>` | 6.01 | 1.00 |
| Ouro-1.4B | 4 | repeated `<|endoftext|>` | 6.27 | 1.00 |
| Ouro-2.6B | 2 | repeated word fragment | 5.08 | 0.01 |
| Ouro-2.6B | 4 | repeated word fragment | 6.36 | 0.00 |

The decoded sequences make the mechanism concrete: moderate temperature produces repetitive but structured text; large temperature produces a degenerate argmax fixed point. Ouro-1.4B repeats `<|endoftext|>`, while Ouro-2.6B repeats a short word fragment. This is not evidence that the hidden state has stopped moving.

![Causal temperature switches](looped_report/figures/deep_temp_switch.png)

**Figure 16b.** Causal temperature switches at step 600 using the same saved cache. Switching from $T=1$ to $T=2$ raises predictive entropy but does not reach the EOS fixed point within the next 600 steps. Switching from $T=2$ back to $T=1$ abolishes EOS and produces a large hidden-state response. The EOS regime is therefore reversible rather than absorbing.

## 8. Precision floor and matched trained/Base controls

![Matched trained/Base geometry](looped_report/figures/deep_trained_base_geometry.png)

**Figure 17.** Matched Inkling trained/Base LOOP dynamics at $r=30$, $R=3$, prompt 0. Base has higher token entropy and a higher-dimensional PCA footprint, while trained Inkling moves faster in state space. Both reach similar final amplification, so "faster divergence" is specifically a token-latency statement.



![Zero-radius floor](looped_report/figures/final_inkling_zero_radius_floor.png)

**Figure 18.** The bfloat16 matched Inkling grid diverges at exactly $r=0$, with nonzero initial readout separation. Those runs are floor-flagged. FP32 $r=0.001$ provides a resolved perturbation scale for the trained/Base comparison.

The Base checkpoint is not a random control and "faster" here means **earlier token divergence and shorter latency**, not inference speed. Both checkpoints use the same looped architecture; Base is the pretrained checkpoint released before post-training. At $r=0.001$, Base LOOP reaches full window divergence with median first flip 32, while post-trained Inkling is partial and slow. Seeds 7102 and 7103 replicate this contrast; Base AR remains stable.

## 9. Relation to `main.tex`

| Topic | Earlier main.tex | New looped-model result |
|---|---|---|
| AR divergence | Discrete threshold crossing at low-margin tokens | Confirmed; threshold moves with horizon, prompt, and $R$ |
| Closed-loop saturation | Trained models saturate in high-margin regimes | Tokens can saturate while hidden states keep drifting or amplifying |
| Margin regulation | $m_t/T$ explains entry into high-margin regimes | Useful but not sufficient: fixed tokens and high margin do not imply a fixed state |
| Recurrence depth | Not a control in the earlier manuscript | $R$ creates periodic token regimes, open drift, and non-monotonic transitions |
| Perturbation geometry | Local block Jacobians stretch but rotate | End-to-end LOOP feedback can align perturbations onto a low-dimensional subspace; AR does not |
| Random control | randQwen stays low-margin and amplifies slowly | Checkpoint-specific; random Ouro-1.4B remains diffuse at high $T$, and Base is pretrained rather than random |
| Recurrence plots | DET/LAM are descriptive | Same; used alongside return maps, periodicity, and PCA geometry |

The earlier manuscript established that greedy divergence is a threshold crossing, that continuous amplification requires feedback, and that trained models often saturate in high-margin regimes. The looped-model results support those points but add three important qualifications:

1. **Recurrence depth is a control parameter.** $R$ can create periodic token attractors, open state drift, and non-monotonic transitions.
2. **Token saturation is not state saturation.** Inkling and Huginn can remain in an elevated hidden-response regime after the argmax becomes fixed or periodic.
3. **High-temperature stabilization is learned.** Trained Ouro collapses to a degenerate token fixed point at large $T$, whereas random Ouro-1.4B weights remain diffuse.

The perturbation-subspace result is consistent with the earlier local-Jacobian analysis rather than a replacement for it. `main.tex` showed that stretching directions rotate across individual blocks. The new measurement is end-to-end: recurrent feedback can still organize the final perturbation into a low-dimensional subspace even when local block directions rotate.

## 10. What is established, and what is not

**Established:**

- AR divergence is threshold-like and horizon-dependent.
- $R$ changes periodicity, trajectory closure, and hidden-state gain.
- Token divergence and hidden-state amplification can dissociate.
- LOOP feedback can align perturbations onto a low-dimensional subspace; AR does not show the same alignment at small $R$.
- Post-trained Inkling and Base differ in layer-resolved recurrent gain and token-divergence latency.
- Large $T$ can produce a degenerate token fixed point in trained Ouro.
- The $r=0$ bfloat16 Inkling divergence is a numerical-floor artifact.

**Not established:**

- No positive asymptotic Lyapunov exponent is measured.
- RQA, PCA loops, and periodicity are not treated as proof of chaos.
- The power-law exponents are finite-window descriptors.
- Random initialization is not treated as a clean post-training ablation.
- A threshold or periodic regime on one prompt is not promoted to a universal law.

## 11. Reproducibility

- Master run table: `results/looped_expanded/analysis/expanded_summary.csv`.
- Deep dynamics metrics: `looped_report/metrics/*.csv`.
- Figure suite: `results/looped_expanded/deep_figures/`.
- Exact recipes and continuation details: `looped_expanded_methods.md`.
- Final source and PDF: `looped_report.md` and `looped_report/looped_report.pdf`.

The root `unified.md` and `unified.pdf` are not modified. No ZIP archive is produced. Failed or unrecovered runs are absent from the metrics, never treated as zero-divergence runs.
