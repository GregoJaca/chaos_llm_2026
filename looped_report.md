# Looped language models: calibrated divergence, feedback controls, and recurrence

**A five-mode perturbation study of Ouro-1.4B, Ouro-2.6B, Huginn-0125, SenseNova-Loop-9B, Inkling-2-Mini, and Inkling-2-Mini-Base**

Generated 2026-12-18 20:31 UTC from the saved experiment files. Source tables: `results/looped/analysis/`; figures: `results/looped/figures/`; recurrence atlas: `results/looped/rp_suite/`. This report is separate from the earlier `unified.md`/`unified.pdf` analysis.

**Delivery:** [PDF](http://100.101.197.82:8898/looped_report.pdf) · [HTML](http://100.101.197.82:8898/looped_report.html) · [recurrence atlas ZIP](http://100.101.197.82:8898/looped_rp_suite.zip)

## Summary

- In the main $T=400$, $K=16$ runs, AR window-divergence ranges from 0.69 to 1.00 across the six checkpoints; LOOP is 1.00 in all six.
- Median first-flip latency spans 5–136 steps in AR and 1–67 steps in LOOP. These medians are over rows that flip and are not window-onset times.
- The FP32 calibration shows a sharp AR threshold, while LOOP reaches 100% window divergence even at the smallest tested radii (Ouro-1.4B $r=0.003$, Ouro-2.6B $r=0.01$, Huginn $r=0.3$).
- The bfloat16 models have a nonzero small-radius response. Inkling-Base already window-diverges in 87.5% of rows at $r=0$, so it is a negative control, not a calibrated model.
- Inkling's $T=100$ calibration understates divergence: at $r=100$, the $T=300$, $K=16$ check gives AR window-divergence 1.00 with median first flip 94, versus 0.375 at $T=100$.
- The recurrence atlas contains 5,995 PNGs from 72 saved reference trajectories, including 162 curated copies and a machine-readable catalog.
- TF main window-divergence fractions are 0%, 0%, 0%, 0%, 0%, 0%; isolated flips are not treated as sustained divergence.
- REPLAY main window-divergence fractions are 0%, 0%, 0%, 0%, 0%, 0%; isolated flips are not treated as sustained divergence.
- CRN main window-divergence fractions are 0%, 0%, 0%, 0%, 0%, 0%; isolated flips are not treated as sustained divergence.

The central comparison is between **autoregressive token feedback** and **closed-loop soft-embedding feedback**. The experiment does not fit a Lyapunov exponent or prove deterministic chaos. It measures whether small prompt perturbations grow, whether they change the emitted token stream, how the response depends on perturbation size and loop count, and whether hidden-state trajectories contain repeated sequences.

## 1. Models and experimental scope

Six checkpoints were studied with the same prompt, perturbation construction, seed, and measurement code: `ByteDance/Ouro-1.4B`, `ByteDance/Ouro-2.6B`, `tomg-group-umd/huginn-0125`, `sensenova/SenseNova-Loop-9B`, `thinkingmachines/Inkling-2-Mini`, and `thinkingmachines/Inkling-2-Mini-Base`. Five use their normal pretrained weights. The sixth, Inkling-2-Mini-Base, is a pretrained **base** checkpoint rather than a randomly initialized network; it is retained as a separate negative control because its calibration behavior is dominated by a numerical/batch floor. In addition, every trained checkpoint has an architecture-matched **random-initialization** control at the main horizon.

### Table 1. Models and calibrated protocol

| Model | dtype | layers | hidden | native R | selected R | radius r | probed layers | K | T |
|---|---|---|---|---|---|---|---|---|---|
| Ouro-1.4B (FP32) | FP32 | 24 | 2048 | 4 | 4 | 1 | 12 | 16 | 400 |
| Ouro-2.6B (FP32) | FP32 | 48 | 2048 | 4 | 4 | 3 | 12 | 16 | 400 |
| Huginn-0125 (FP32) | FP32 | 8 | 5280 | 32 | 4 | 100 | 8 | 16 | 400 |
| SenseNova-Loop-9B (bf16) | bf16 | 32 | 4096 | 2 | 2 | 3 | 14 | 16 | 400 |
| Inkling-2-Mini (bf16) | bf16 | 24 | 2304 | 3 | 3 | 100 | 15 | 16 | 400 |
| Inkling-2-Mini-Base (bf16) | bf16 | 24 | 2304 | 3 | 3 | 100 | 15 | 16 | 400 |

**Ouro-1.4B and Ouro-2.6B.** The adapter repeats the entire shared transformer stack. The model configuration sets four recurrent steps and exposes per-pass adaptive exit probabilities. In this experiment the number of passes is forced to the selected value $R$; the saved exit distributions are diagnostics, not a variable-compute decoding scheme.

**Huginn-0125.** The model has a prelude, a recurrent core, and a coda. Its configuration default is 32 recurrent steps. We use $R=4$ after the calibration and $R$-sweep because it gives a useful non-trivial divergence window without forcing a 32-pass run in every condition.

**SenseNova-Loop-9B.** The checkpoint has 32 physical layers, a looped middle block, two-stream residual mixing, and hybrid attention. The selected $R=2$ is its native recurrent setting.

**Inkling-2-Mini and Inkling-2-Mini-Base.** The recurrent block spans decoder layers 6 through 17 and is executed three times. The selected $R=3$ is the native setting. These checkpoints were run in bfloat16; the Base checkpoint is not treated as interchangeable with random initialization.

The physical layers, hidden widths, native loop settings, and selected settings are listed in Table 1. A perturbation radius is **not** directly comparable across different hidden widths: it is the norm of the full prompt-embedding perturbation, not a per-coordinate or per-token scale.

## 2. Experimental design

### 2.1 Fixed prompt

All models receive exactly the same text:

> Explain how ocean currents work and why they matter for climate. Cover wind-driven circulation, thermohaline circulation, the Coriolis effect, upwelling, El Nino and La Nina, and the role of the oceans in storing heat and carbon. Describe the observational methods used to map currents.

The prompt occupies 59 tokens for Ouro, 62 for Huginn and Inkling, and 61 for SenseNova. Prompt 0 from `prompts_long2.txt` is used throughout. This is one deliberately fixed prompt, not a prompt-distribution sample.

### 2.2 Prompt perturbations

Let the unperturbed prompt embedding matrix be $E\in\mathbb{R}^{P\times D}$. For direction $k$, draw

$$
U_k\sim\mathcal N(0,I_{PD}),\qquad \widetilde U_k=r\frac{U_k}{\lVert U_k\rVert_2}.
$$

The perturbed prompt is $E+\widetilde U_k$. The addition is performed in float32 and then cast to the model's embedding dtype. Thus $r$ is the **total L2 norm over all $P\times D$ prompt coordinates**, not a per-token radius. Directions are generated with NumPy seed 7101. Row 0 is always the unperturbed reference; rows 1 through $K$ are perturbed directions.

### 2.3 Five feedback modes

The modes differ only in the layer-0 embedding supplied at each generated position. The model still executes its full recurrent computation in every mode.

1. **AR — autoregressive.** Each row feeds the vocabulary embedding of its own argmax token. Perturbations can change both the network state and the emitted token stream.
2. **TF — teacher forced.** Every row feeds the fixed token embeddings from the unperturbed AR reference stream. The emitted-token feedback is removed, so any top-1 difference reflects hidden-state propagation through the network rather than a changed token input.
3. **LOOP — closed-loop soft embedding.** Each row forms $p_t=\operatorname{softmax}(z_t/1.0)$ and feeds its own probability-weighted expected embedding $\sum_v p_t(v)\Phi(v)$. Temperature is 1.0 in every reported run.
4. **REPLAY — replayed soft embeddings.** Every row feeds the saved soft-embedding sequence $e_t^{\mathrm{LOOP,ref}}$ from the unperturbed LOOP run. This preserves the smooth, continuous input distribution but removes each row's own closed-loop feedback.
5. **CRN — common random numbers.** One token is sampled from the unperturbed reference row's softmax distribution with a fixed generator seed (7), and the same token is fed to every row. This removes own-token feedback while retaining discrete sampling noise common to all rows.

A top-1 flip at step $t$ means that a perturbed row's argmax token differs from row 0's argmax token **in the same mode**. In REPLAY and CRN, row 0 is therefore not necessarily the same token stream as the AR reference.

### 2.4 Horizons, directions, and loop counts

The main comparison uses $T=400$ generated steps and $K=16$ perturbation directions for every checkpoint. Random-initialization controls use $T=250$ and $K=8$; trained and random results are compared on the first 250 steps. Calibration uses $K=8$, $T=150$ by default, with the exceptions stated in Table 2. The Inkling long-horizon calibration uses $T=300$, $K=16$.

The selected $R$ is the number of recurrent passes **including the first pass**. It is not the number of extra passes. The $R$-sweeps vary this count at the calibrated radius; their results and the selection rationale are reported in Section 5.

## 3. Measurements and exact definitions

### 3.1 Token divergence

For perturbed row $k$, define

$$
f_k(t)=\mathbf 1[\arg\max z_k(t)\ne\arg\max z_0(t)].
$$

- **Any-flip fraction:** the fraction of rows with at least one flip during the horizon.
- **Window-diverged fraction:** the fraction of rows with at least one length-50 window containing 25 or more flips. This rejects isolated token changes while remaining sensitive to sustained divergence. For the $T=250$ random-control comparison the same 50-step window and 25-flip threshold are used.
- **Median first flip:** the median of the first flip index over rows that flip at least once. It is undefined when no row flips.
- **Median window onset:** the earliest start index of a qualifying 50-step window, again over rows with such a window. It is often zero in LOOP mode because the first 50 steps already contain 25 flips; it should not be read as latency.

Window-divergence is a binary, finite-horizon measurement. It is not a claim that every later token differs, nor a direct estimate of a divergence rate.

### 3.2 Hidden-state response

Let $h_k(t)$ be the final readout hidden state after processing generated step $t$. The saved distance is

$$
d_k(t)=\lVert h_k(t)-h_0(t)\rVert_2.
$$

Unless stated otherwise, $dh(t)$ is the median of $d_k(t)$ over the $K$ directions. In particular, $dh(0)$ is the response after the first generated-token forward pass and is **not** the input radius $r$. The reported amplification is

$$
A(T)=\frac{dh(T-1)}{dh(0)}.
$$

Both $dh(0)$ and $dh(T-1)$ are reported because their ratio is unstable when the initial response is at a numerical floor.

### 3.3 Within-token pass dynamics

For each probed layer and pass boundary $p$, the engine records the L2 perturbation distance $dh_{\mathrm{pass}}(p,t)$ between each perturbed row and row 0. The per-pass growth at a token step is the median over rows of

$$
g_p(t)=\frac{dh_{\mathrm{pass}}(p+1,t)}{dh_{\mathrm{pass}}(p,t)},
$$

using only finite ratios with positive denominator. The summary pass-growth value is the geometric mean of the available $g_p$ values over pass boundaries. A value above one means that, on median, the perturbation distance increases from one pass to the next within the same token.

The reference pass-state trajectory $h_{\mathrm{ref},p}(t)$ is also saved. It is the normalized state at a model-specific loop boundary: after each full Ouro stack, after each Huginn core iteration, after each SenseNova looped-block execution, or after each Inkling loop-block execution. It need not equal the final readout state when the architecture has additional post-loop processing.

Two additional reference summaries are used:

- **Pass cosine:** median over tokens of $\cos(h_{\mathrm{ref},p},h_{\mathrm{ref},p+1})$; the table also gives the first-to-last-pass cosine.
- **Pass norm growth:** ratio of median norms of the last and first reference pass states.

### 3.4 Reference-token loops

`detect_loop_onset` searches for an exact repeated terminal token sequence with period 1 through 128. A loop is accepted only if the repeated tail covers at least 24 tokens and at least three periods. The table reports whether a loop was found and its period. This is a finite-horizon pattern test, not evidence that the sequence will repeat forever.

### 3.5 Recurrence plots and RQA

For a reference hidden-state sequence $h_0,\ldots,h_{T-1}$, the recurrence plot uses cosine distance

$$
d_{ij}=1-\frac{h_i^\top h_j}{\lVert h_i\rVert\lVert h_j\rVert}.
$$

One global threshold is chosen per trajectory so that the off-Theiler-line recurrence rate is RR = 0.03. Theiler = 1 excludes only the diagonal $|i-j|<1$. The diagonal is displayed but excluded from statistics. RQA is computed on the **unperturbed reference trajectory of each mode**, not on an average or on the perturbed ensemble.

- **DET:** fraction of recurrence points on diagonal lines of length at least 2.
- **LAM:** fraction of recurrence points on vertical lines of length at least 2.
- **ENTR:** Shannon entropy, using natural logarithms, of the diagonal-line-length distribution.
- **TT:** mean length of vertical lines of length at least 2.
- **Cross-mode Jaccard:** intersection divided by union of two thresholded readout recurrence matrices over valid off-diagonal entries.
- **CRP diagonal synchronization:** mean of the cross-recurrence matrix diagonal over valid indices.

Higher DET means more repeated local sequences in that finite trajectory. It does not by itself establish low-dimensional chaos. Because each trajectory has its own distance threshold, cross-mode Jaccard measures similarity of recurrence structure, not equality of hidden states.

## 4. Calibration: perturbation radius and the first useful divergence window

A useful calibration must do more than maximize divergence. At very small $r$, all rows remain close to the reference and the window-divergence fraction is zero. At very large $r$, almost all rows diverge and there is little dynamic range. We therefore selected the smallest tested radius that gives a substantial, non-trivial fraction of window-diverged rows, while keeping a useful latency before the horizon.

### Table 2. Calibration sweeps (window-diverged fraction)

| Model | T | K | R | r: AR win / LOOP win |
|---|---|---|---|---|
| Ouro-1.4B (FP32) | 300 | 16 | 4 | 0.003: 0.00/1.00; 0.01: 0.00/1.00; 0.03: 0.00/1.00; 0.1: 0.00/1.00; 0.3: 0.12/1.00; 1: 0.88/1.00 |
| Ouro-2.6B (FP32) | 150 | 8 | 4 | 0.01: 0.00/1.00; 0.03: 0.00/1.00; 0.1: 0.00/1.00; 0.3: 0.00/1.00; 1: 0.00/1.00; 3: 0.62/1.00 |
| Huginn-0125 (FP32) | 150 | 8 | 4 | 0.3: 0.00/1.00; 1: 0.00/0.88; 3: 0.00/0.88; 10: 0.00/1.00; 30: 0.00/1.00; 100: 0.88/0.88 |
| SenseNova-Loop-9B (bf16) | 150 | 8 | 2 | 0.3: 0.12/1.00; 1: 0.12/1.00; 3: 1.00/1.00; 10: 1.00/1.00; 30: 1.00/1.00; 100: 1.00/1.00 |
| Inkling-2-Mini (bf16) | 100 | 8 | 3 | 1: 0.00/0.00; 3: 0.00/0.00; 10: 0.00/0.00; 30: 0.12/0.25; 100: 0.38/0.50; 300: 0.75/1.00 |
| Inkling-2-Mini-Base (bf16) | 100 | 8 | 3 | 0: 0.88/1.00; 1: 1.00/1.00; 10: 0.62/1.00; 30: 1.00/1.00; 100: 1.00/1.00; 300: 1.00/1.00 |
Ouro-1.4B used T=300 K=16; Inkling-2-Mini used T=100 K=8. Inkling-2-Mini's T=300 K=16 long-horizon sweep (`sweep_lh`) is reported in the text and Fig. 3.

![Figure 1. Window-diverged fraction versus prompt-embedding radius. Each point is the fraction of perturbed rows with at least 25 top-1 flips in a 50-step window. Blue: AR; green dashed: LOOP. Orange triangles show the Inkling T=300, K=16 long-horizon check. The horizontal axis is logarithmic.](looped_report/figures/fig01_calibration_divergence.png)

**Figure 1.** Window-diverged fraction versus perturbation radius. The AR curves have a sharp transition; LOOP mode is already window-divergent at the smallest tested radii for the FP32 checkpoints. The Inkling short-horizon curve understates divergence relative to its long-horizon check.

### 4.1 FP32 checkpoints

- **Ouro-1.4B:** AR window-divergence is 0 at $r\leq0.1$, 0.125 at $r=0.3$, and 0.875 at $r=1$ with $T=300$, $K=16$. LOOP is 1.00 at every tested radius down to $r=0.003$. We select $r=1$.
- **Ouro-2.6B:** AR is 0 through $r=1$ and 0.625 at $r=3$. LOOP is 1.00 at every tested radius down to $r=0.01$. We select $r=3$.
- **Huginn-0125:** AR is 0 through $r=30$ and 0.875 at $r=100$. LOOP is 0.875 at $r=1$ and $r=3$, and 1.00 at the other tested radii. We select $r=100$.

The LOOP result at very small radius is not explained by a large initial response alone. For example, Ouro-1.4B at $r=0.003$ has median $dh(0)=0.047$ and median first flip 11 steps; Ouro-2.6B at $r=0.01$ has $dh(0)=0.054$ and median first flip 20 steps. Soft feedback therefore has no observed subcritical window-divergence regime in these FP32 tests, whereas AR does.

### 4.2 bfloat16 checkpoints and the numerical floor

The bfloat16 checkpoints require a separate interpretation because the measured initial response does not approach zero smoothly with $r$.

- **SenseNova-Loop-9B:** AR window-divergence is 0.125 at $r=0.3$ and $r=1$, and 1.00 from $r=3$ onward. LOOP is 1.00 at all tested radii. The median AR $dh(0)$ is approximately 2.0 at $r=0.3$, 2.5 at $r=1$, 5.0 at $r=3$, 45.7 at $r=10$, 143.8 at $r=30$, and 154.3 at $r=100$. We select $r=3$ as the first fully window-diverging AR point.
- **Inkling-2-Mini:** the $T=100$, $K=8$ sweep gives AR window-divergence 0 at $r=1,3,10$, 0.125 at $r=30$, 0.375 at $r=100$, and 0.75 at $r=300$. The corresponding LOOP values are 0, 0, 0, 0.25, 0.50, and 1.00. The short horizon clips many divergences near the end of generation.
- **Inkling-2-Mini-Base:** at $r=0$, AR already has any-flip fraction 1.00, window-diverged fraction 0.875, and $dh(0)\approx4.0$. Identical prompt inputs in different batch rows can produce different top-1 tokens. The radius calibration is therefore not meaningful for this checkpoint; $r=100$ is retained only as a fixed reporting condition, not as a calibrated threshold.

The Inkling long-horizon check ($T=300$, $K=16$) changes the picture. At $r=100,150,200,300$, AR window-divergence is 1.00 in every case; median first flip is 94, 48.5, 3, and 3 steps, and median window onset is 69.5, 34.5, 0, and 0. LOOP window-divergence is also 1.00 at all four radii; median first flip is 67, 67, 66, and 1.5 steps. We select $r=100$ for the $T=400$ main run because it provides a delayed AR response without selecting the most aggressive radius.

![Figure 2. Median initial readout response dh(0) versus radius. Both axes are logarithmic. FP32 responses are approximately linear or power-law in radius; bfloat16 models show a nonzero floor at small radius.](looped_report/figures/fig02_initial_response.png)

**Figure 2.** Median initial readout response $dh(0)$ versus radius. This is the response after the first generated-token forward pass, not the input perturbation norm. The bfloat16 curves flatten at small radius rather than continuing to zero.

### 4.3 Curve fits and universality

All fits use `src/chaos_llm/curvefit.py`. The library tries a fixed set of linear, logarithmic, power, exponential, saturating, Hill, and logistic forms, fits in the appropriate native or log domain, and ranks by BIC. Table 3a reports the selected fit of window-diverged fraction versus radius; Table 3b reports the selected fit of $dh(0)$ versus radius. Parameters are point estimates; standard errors are omitted because several fits have only six points and nearly step-like data.

### Table 3a. BIC-selected fits of window divergence versus radius

| Model | mode | family | parameters | R2 | r50 | r_c |
|---|---|---|---|---|---|---|
| Ouro-1.4B (FP32) | AR | hill | c=-8.355e-09;a=0.875;b=13.92;k=0.3412 | 1.0 | 1.0 | 0.3412 |
| Ouro-1.4B (FP32) | LOOP | saturated/empty |  |  |  |  |
| Ouro-2.6B (FP32) | AR | hill | c=-5.874e-08;a=1.156;b=13.97;k=2.965 | 1.0 | 3.0 | 2.965 |
| Ouro-2.6B (FP32) | LOOP | saturated/empty |  |  |  |  |
| Huginn-0125 (FP32) | AR | hill | c=-5.26e-08;a=1.554;b=13.16;k=98.09 | 1.0 | 100.0 | 98.09 |
| Huginn-0125 (FP32) | LOOP | loglogistic0 | a=0.95;k=122.1;b=12.32 | 0.2 |  |  |
| SenseNova-Loop-9B (bf16) | AR | hill | c=0.125;a=0.875;b=20;k=1.723 | 1.0 | 3.0 | 1.723 |
| SenseNova-Loop-9B (bf16) | LOOP | saturated/empty |  |  |  |  |
| Inkling-2-Mini (bf16) | AR | hill | c=-0.0116;a=1.156;b=1.211;k=174.4 | 0.9981 | 300.0 | 174.4 |
| Inkling-2-Mini (bf16) | LOOP | hill | c=-0.03611;a=2.317;b=0.8567;k=386.4 | 0.9909 | 100.0 | 386.4 |
| Inkling-2-Mini-Base (bf16) | AR | hill | c=0.8125;a=0.1876;b=20;k=21.01 | 0.375 | 1.0 | 21.01 |
| Inkling-2-Mini-Base (bf16) | LOOP | saturated/empty |  |  |  |  |
For Hill: $y=c+a r^b/(k^b+r^b)$; for loglogistic0: $y=a/[1+(r/k)^b]$. $r_c=k$ is the half-rise radius. Saturated or flat curves are not given a threshold interpretation.

### Table 3b. Fits of initial readout response dh0 versus radius

| Model | mode | family | parameters | R2 | power+offset parameters |
|---|---|---|---|---|---|
| Ouro-1.4B (FP32) | AR | linear | a=-0.01693;b=1.232 | 0.9963 | c=0.009062;a=1.222;b=1.184 |
| Ouro-1.4B (FP32) | LOOP | power | a=12.78;b=0.953 | 0.9868 | c=-0.07292;a=11.71;b=0.8514 |
| Ouro-2.6B (FP32) | AR | power | a=1.413;b=1.082 | 0.9232 | c=0.04942;a=1.184;b=1.486 |
| Ouro-2.6B (FP32) | LOOP | power | a=12;b=1.202 | 0.985 | c=-0.4773;a=14.03;b=0.9886 |
| Huginn-0125 (FP32) | AR | power | a=0.06674;b=1.026 | 0.9931 | c=0.03188;a=0.04517;b=1.126 |
| Huginn-0125 (FP32) | LOOP | power | a=0.1268;b=1.023 | 0.9997 | c=-0.009629;a=0.1273;b=1.026 |
| SenseNova-Loop-9B (bf16) | AR | power | a=3.778;b=0.8906 | 0.6093 | c=-55.41;a=60.5;b=0.2843 |
| SenseNova-Loop-9B (bf16) | LOOP | power | a=3.68;b=0.8989 | 0.5779 | c=-57.66;a=62.84;b=0.2771 |
| Inkling-2-Mini (bf16) | AR | power | a=3.848;b=0.3752 | 0.5648 | c=6.481;a=0.002274;b=1.787 |
| Inkling-2-Mini (bf16) | LOOP | power+offset | c=5.819;a=0.001157;b=1.917 | 0.9999 | c=5.819;a=0.001157;b=1.917 |
| Inkling-2-Mini-Base (bf16) | AR | power+offset | c=3.801;a=0.01004;b=1.49 | 0.9997 | c=3.801;a=0.01004;b=1.49 |
| Inkling-2-Mini-Base (bf16) | LOOP | power+offset | c=4.073;a=0.01255;b=1.462 | 0.9999 | c=4.073;a=0.01255;b=1.462 |
Linear: $y=a+br$; power: $y=ar^b$; power+offset: $y=c+ar^b$. A nonzero offset is consistent with a numerical floor, but is not by itself proof of one.

![Figure 3. Median first-flip latency versus radius. Only rows with at least one flip contribute. AR latency drops sharply near the divergence threshold. LOOP latency is finite across the tested FP32 radii.](looped_report/figures/fig03_calibration_latency.png)

**Figure 3.** Median first top-1 flip versus radius, over rows that flip. The Inkling short-horizon points are shown with their long-horizon check; latency and window onset are different quantities.

![Figure 4. AR collapse against normalized radius r/r_c, where r_c is the half-rise parameter of the fitted Hill curve. The four curves are plotted together to test approximate data collapse; they are not forced to share parameters.](looped_report/figures/fig04_ar_collapse.png)

**Figure 4.** AR window-divergence versus $r/r_c$. The fitted half-rise radii are 0.3412, 2.965, 98.09, and 1.723 for Ouro-1.4B, Ouro-2.6B, Huginn-0125, and SenseNova-Loop-9B. The curves have similar transition locations after normalization but are **not** an exact universal collapse: their slopes, offsets, precisions, and calibration horizons differ.

The fitted AR thresholds line up with the manually selected reporting radii: the selected $r/r_c$ values are approximately 2.93, 1.01, 1.02, and 1.74. This is a useful consistency check on calibration, not evidence for a single parameter-free law. The LOOP curves are mostly saturated and do not support a subcritical-window threshold. The Inkling-Base fit has low $R^2$ and is dominated by the floor, so its fitted threshold is not interpreted physically.

The $dh(0)$ fits reinforce the same distinction. FP32 responses are close to power laws or linear functions of $r$; the bfloat16 models are better described by a nonzero offset plus a steep power term. An offset is **consistent with** a numerical floor, but a fit alone cannot distinguish numerical roundoff, batch non-determinism, quantization, and genuine nonlinear response. The direct $r=0$ Base test is the stronger evidence for a floor.

## 5. Loop-count sweep at the calibrated radius

After choosing $r$, we varied $R$ while holding the prompt, radius, and feedback mode fixed. These runs use $T=150$, $K=8$, except Inkling, which uses $T=200$. They are shorter than the main runs and are used to choose a loop count, not as a replacement for the main comparison.

### Table 6. R-sweeps at calibrated radius

| Model | R | AR any | AR win | AR medT | LOOP any | LOOP win | LOOP medT | AR dh0 | LOOP dh0 |
|---|---|---|---|---|---|---|---|---|---|
| Ouro-1.4B | 1 | 0.62 | 0.62 | 106 | 0.88 | 0.00 | 33 | 1.15 | 0.82 |
| Ouro-1.4B | 2 | 0.25 | 0.25 | 28 | 0.88 | 0.12 | 12 | 1.55 | 1.51 |
| Ouro-1.4B | 4 | 0.62 | 0.25 | 136 | 1.00 | 1.00 | 3 | 1.19 | 11.45 |
| Ouro-1.4B | 8 | 0.00 | 0.00 | - | 1.00 | 1.00 | 3.5 | 1.12 | 3.18 |
| Ouro-2.6B | 1 | 0.75 | 0.75 | 9 | 1.00 | 0.00 | 10 | 7.68 | 4.27 |
| Ouro-2.6B | 2 | 1.00 | 1.00 | 5 | 1.00 | 0.12 | 9 | 8.17 | 9.90 |
| Ouro-2.6B | 4 | 0.62 | 0.62 | 16 | 1.00 | 1.00 | 1 | 6.11 | 41.01 |
| Ouro-2.6B | 8 | 1.00 | 1.00 | 0 | 1.00 | 1.00 | 0 | 68.48 | 23.15 |
| Huginn-0125 | 2 | 0.38 | 0.25 | 2 | 1.00 | 0.38 | 2 | 10.00 | 13.65 |
| Huginn-0125 | 4 | 0.88 | 0.88 | 5 | 1.00 | 0.88 | 1 | 8.12 | 14.32 |
| Huginn-0125 | 8 | 1.00 | 0.25 | 46 | 1.00 | 0.38 | 4 | 7.57 | 11.95 |
| Huginn-0125 | 16 | 0.75 | 0.75 | 5 | 1.00 | 1.00 | 3.5 | 8.20 | 12.54 |
| SenseNova-Loop-9B | 1 | 0.75 | 0.62 | 76.5 | 1.00 | 1.00 | 30 | 8.04 | 8.09 |
| SenseNova-Loop-9B | 2 | 1.00 | 1.00 | 19.5 | 1.00 | 1.00 | 3 | 5.01 | 5.24 |
| SenseNova-Loop-9B | 3 | 0.62 | 0.50 | 93 | 1.00 | 1.00 | 6 | 4.93 | 5.16 |
| SenseNova-Loop-9B | 4 | 1.00 | 1.00 | 15 | 1.00 | 1.00 | 1 | 8.01 | 51.20 |
| Inkling-2-Mini | 1 | 1.00 | 1.00 | 5 | 1.00 | 1.00 | 1 | 37.41 | 50.91 |
| Inkling-2-Mini | 2 | 1.00 | 1.00 | 16 | 1.00 | 1.00 | 5 | 33.23 | 33.66 |
| Inkling-2-Mini | 3 | 1.00 | 1.00 | 94 | 1.00 | 0.88 | 79 | 14.57 | 13.79 |
| Inkling-2-Mini | 4 | 0.75 | 0.75 | 20 | 1.00 | 1.00 | 1 | 20.61 | 75.66 |
| Inkling-2-Mini | 6 | 0.38 | 0.38 | 48 | 1.00 | 1.00 | 2 | 18.05 | 55.68 |

![Figure 5. Window-diverged fraction versus loop count R at the calibrated radius. Blue: AR; green: LOOP. Each R includes the first pass.](looped_report/figures/fig05_rsweep_divergence.png)

**Figure 5.** Divergence versus loop count. There is no monotonic rule across models; the response depends on the interaction between recurrence depth and feedback mode.

![Figure 6. Median first-flip latency versus loop count. The vertical axis uses a symmetric-log scale so that zero and nonzero latencies can be shown together.](looped_report/figures/fig06_rsweep_latency.png)

**Figure 6.** Median first-flip latency versus $R$, over rows with at least one flip. A point at zero means that some qualifying rows differ at the first generated position.

![Figure 7. Geometric-mean within-token pass growth at t=0 versus loop count. Values above one indicate that the perturbation distance increases across pass boundaries within the first token.](looped_report/figures/fig07_rsweep_pass_growth.png)

**Figure 7.** Per-pass amplification at $t=0$ versus $R$. This is a within-token measurement and should not be confused with growth over generated-token steps.

**Selection rationale.** Ouro-1.4B and Ouro-2.6B use their native $R=4$. At $R=4$, LOOP reaches window-divergence 1.00 in both; the AR fractions are 0.25 and 0.625 in the shorter $R$-sweep, consistent with a non-trivial transition. Huginn uses $R=4$ rather than its default 32 because $R=4$ gives AR window-divergence 0.875 and LOOP 0.875 in the sweep; $R=16$ is also strongly divergent and is noted as an alternative, not discarded. SenseNova keeps its native $R=2$, where LOOP is 1.00 and AR is 1.00 in the sweep. Inkling keeps native $R=3$, where the longer main horizon is important: the $T=200$ sweep gives AR 1.00 and LOOP 0.875, with median first flips 94 and 79 steps. These choices favor an informative regime over the largest possible divergence.

## 6. Main five-mode comparison

The main runs use the calibrated $r$ and selected $R$ from Table 1, with $T=400$ and $K=16$. Every model has all five modes. Table 4a gives token-divergence and readout-response quantities; Table 4b gives within-token and reference-token summaries.

### Table 4a. Main five-mode divergence and readout response (T=400, K=16)

| Model | mode | any | win | med first | dh0 | dh(T) | amp | token loop | read DET |
|---|---|---|---|---|---|---|---|---|---|
| Ouro-1.4B | AR | 1.00 | 1.00 | 136 | 1.23 | 58.83 | 47.74 | 0/- | 0.41 |
| Ouro-1.4B | TF | 1.00 | 0.00 | 136 | 1.23 | 5.14 | 4.17 | 0/- | 0.41 |
| Ouro-1.4B | LOOP | 1.00 | 1.00 | 3 | 11.64 | 53.13 | 4.57 | 1/13 | 0.91 |
| Ouro-1.4B | REPLAY | 0.94 | 0.00 | 29 | 5.99 | 2.62 | 0.44 | 1/13 | 0.91 |
| Ouro-1.4B | CRN | 1.00 | 0.00 | 42 | 1.28 | 0.11 | 0.09 | 0/- | 0.38 |
| Ouro-2.6B | AR | 0.94 | 0.94 | 20 | 5.60 | 69.91 | 12.48 | 0/- | 0.56 |
| Ouro-2.6B | TF | 0.94 | 0.00 | 20 | 5.60 | 0.64 | 0.11 | 0/- | 0.56 |
| Ouro-2.6B | LOOP | 1.00 | 1.00 | 1 | 40.32 | 57.87 | 1.44 | 1/51 | 0.86 |
| Ouro-2.6B | REPLAY | 1.00 | 0.00 | 2 | 33.67 | 5.19 | 0.15 | 1/51 | 0.86 |
| Ouro-2.6B | CRN | 1.00 | 0.00 | 16.5 | 3.89 | 1.97 | 0.51 | 0/- | 0.43 |
| Huginn-0125 | AR | 0.69 | 0.69 | 5 | 8.11 | 124.66 | 15.38 | 1/62 | 0.63 |
| Huginn-0125 | TF | 0.69 | 0.00 | 5 | 8.11 | 4.94 | 0.61 | 1/62 | 0.63 |
| Huginn-0125 | LOOP | 1.00 | 1.00 | 1 | 13.94 | 121.76 | 8.74 | 1/6 | 0.98 |
| Huginn-0125 | REPLAY | 1.00 | 0.00 | 2.5 | 12.06 | 4.30 | 0.36 | 1/6 | 0.98 |
| Huginn-0125 | CRN | 1.00 | 0.00 | 12 | 8.11 | 3.32 | 0.41 | 0/- | 0.49 |
| SenseNova-Loop-9B | AR | 1.00 | 1.00 | 24 | 5.42 | 180.73 | 33.33 | 0/- | 0.50 |
| SenseNova-Loop-9B | TF | 1.00 | 0.00 | 24 | 5.42 | 3.46 | 0.64 | 0/- | 0.50 |
| SenseNova-Loop-9B | LOOP | 1.00 | 1.00 | 3 | 5.66 | 134.77 | 23.83 | 1/2 | 0.26 |
| SenseNova-Loop-9B | REPLAY | 1.00 | 0.00 | 3 | 5.34 | 15.58 | 2.92 | 1/2 | 0.26 |
| SenseNova-Loop-9B | CRN | 1.00 | 0.00 | 79.5 | 5.42 | 3.74 | 0.69 | 0/- | 0.49 |
| Inkling-2-Mini | AR | 1.00 | 1.00 | 94 | 14.89 | 235.44 | 15.81 | 0/- | 0.43 |
| Inkling-2-Mini | TF | 1.00 | 0.00 | 96.5 | 14.89 | 5.46 | 0.37 | 0/- | 0.43 |
| Inkling-2-Mini | LOOP | 1.00 | 1.00 | 67 | 14.37 | 221.21 | 15.40 | 0/- | 0.45 |
| Inkling-2-Mini | REPLAY | 1.00 | 0.00 | 96 | 13.83 | 5.11 | 0.37 | 0/- | 0.45 |
| Inkling-2-Mini | CRN | 1.00 | 0.00 | 8.5 | 14.89 | 5.83 | 0.39 | 0/- | 0.43 |
| Inkling-2-Mini-Base | AR | 1.00 | 1.00 | 14 | 13.86 | 208.29 | 15.03 | 0/- | 0.55 |
| Inkling-2-Mini-Base | TF | 1.00 | 0.00 | 9 | 13.86 | 7.32 | 0.53 | 0/- | 0.55 |
| Inkling-2-Mini-Base | LOOP | 1.00 | 1.00 | 2 | 14.04 | 143.96 | 10.25 | 0/- | 0.48 |
| Inkling-2-Mini-Base | REPLAY | 1.00 | 0.00 | 20 | 14.34 | 11.26 | 0.79 | 0/- | 0.48 |
| Inkling-2-Mini-Base | CRN | 1.00 | 0.00 | 12 | 13.86 | 5.31 | 0.38 | 0/- | 0.44 |
`token loop` is detector flag / period; `0/-` means no terminal loop was detected. `amp` is $dh(T-1)/dh(0)$.

### Table 4b. Main within-token pass dynamics and token diversity

| Model | mode | pass growth t0 | pass growth t=T | cos p0,pLast | norm growth | unique top-1 |
|---|---|---|---|---|---|---|
| Ouro-1.4B | AR | 1.021 | 1.053 | 0.755 | 1.409 | 160 |
| Ouro-1.4B | TF | 1.021 | 2.081 | 0.755 | 1.409 | 160 |
| Ouro-1.4B | LOOP | 1.879 | 1.041 | 0.771 | 1.053 | 24 |
| Ouro-1.4B | REPLAY | 1.791 | 1.626 | 0.771 | 1.053 | 24 |
| Ouro-1.4B | CRN | 1.353 | 1.120 | 0.710 | 1.516 | 193 |
| Ouro-2.6B | AR | 0.929 | 1.086 | 0.864 | 1.132 | 126 |
| Ouro-2.6B | TF | 0.929 | 1.031 | 0.864 | 1.132 | 126 |
| Ouro-2.6B | LOOP | 1.775 | 1.038 | 0.757 | 1.108 | 76 |
| Ouro-2.6B | REPLAY | 2.014 | 1.439 | 0.757 | 1.108 | 76 |
| Ouro-2.6B | CRN | 0.993 | 1.362 | 0.747 | 1.550 | 175 |
| Huginn-0125 | AR | 0.909 | 1.024 | 0.284 | 1.000 | 47 |
| Huginn-0125 | TF | 0.909 | 1.156 | 0.284 | 1.000 | 47 |
| Huginn-0125 | LOOP | 0.996 | 1.026 | 0.275 | 1.003 | 16 |
| Huginn-0125 | REPLAY | 0.969 | 0.968 | 0.275 | 1.003 | 16 |
| Huginn-0125 | CRN | 0.909 | 1.099 | 0.421 | 1.000 | 143 |
| SenseNova-Loop-9B | AR | 0.742 | 1.892 | 0.592 | 1.650 | 218 |
| SenseNova-Loop-9B | TF | 0.742 | 1.500 | 0.592 | 1.650 | 218 |
| SenseNova-Loop-9B | LOOP | 0.732 | 1.834 | 0.714 | 1.405 | 9 |
| SenseNova-Loop-9B | REPLAY | 0.736 | 2.588 | 0.714 | 1.405 | 9 |
| SenseNova-Loop-9B | CRN | 0.742 | 1.998 | 0.599 | 1.641 | 200 |
| Inkling-2-Mini | AR | 0.974 | 1.409 | 0.418 | 1.716 | 177 |
| Inkling-2-Mini | TF | 0.974 | 1.718 | 0.418 | 1.716 | 178 |
| Inkling-2-Mini | LOOP | 1.061 | 1.418 | 0.418 | 1.710 | 174 |
| Inkling-2-Mini | REPLAY | 1.017 | 1.164 | 0.419 | 1.713 | 175 |
| Inkling-2-Mini | CRN | 0.974 | 0.978 | 0.302 | 1.821 | 162 |
| Inkling-2-Mini-Base | AR | 1.126 | 1.447 | 0.573 | 1.965 | 164 |
| Inkling-2-Mini-Base | TF | 1.126 | 1.828 | 0.573 | 1.962 | 166 |
| Inkling-2-Mini-Base | LOOP | 1.173 | 1.403 | 0.535 | 1.865 | 164 |
| Inkling-2-Mini-Base | REPLAY | 1.229 | 1.635 | 0.535 | 1.863 | 163 |
| Inkling-2-Mini-Base | CRN | 1.126 | 1.702 | 0.545 | 1.814 | 171 |

![Figure 8. Any-flip and window-diverged fractions for the five feedback modes. Each pair of bars is one model; the window criterion requires at least 25 flips in a 50-step window.](looped_report/figures/fig08_main_mode_overview.png)

**Figure 8.** Any-flip and window-diverged fractions in the main runs. A row can flip at least once without meeting the sustained-window criterion.

![Figure 9. Time to first top-1 flip. Each curve is the fraction of perturbation rows that have not flipped by step t. A slower decay means a longer typical latency; the curves do not show whether later flips are sustained.](looped_report/figures/fig09_main_flip_survival.png)

**Figure 9.** Survival curves for time to first flip. These curves include all perturbed rows and therefore complement the median-first-flip entries in Table 4a.

![Figure 10. Median readout hidden-state distance dh(t) versus generated-token step. The vertical axis is logarithmic. Distances compare each perturbed row with the unperturbed row in the same mode.](looped_report/figures/fig10_main_dh_curves.png)

**Figure 10.** Growth and decay of readout-state perturbation distance over generated tokens. The curves describe hidden-state separation, which need not track token divergence monotonically.

![Figure 11. Top-1 flip rasters. Black marks a perturbed row whose argmax token differs from row 0 at that step. Rows are perturbation directions; columns are generated-token steps.](looped_report/figures/fig11_main_flip_rasters.png)

**Figure 11.** Flip rasters make the difference between isolated flips and sustained window divergence visible. The raster is a finite sample of directions, not a continuous density estimate.

**Per-model reading of Table 4a.**
- **Ouro-1.4B:** AR window-divergence 1.00 with median first flip 136; LOOP 1.00 with median first flip 3. All five window fractions: AR 1.00, TF 0.00, LOOP 1.00, REPLAY 0.00, CRN 0.00.
- **Ouro-2.6B:** AR window-divergence 0.94 with median first flip 20; LOOP 1.00 with median first flip 1. All five window fractions: AR 0.94, TF 0.00, LOOP 1.00, REPLAY 0.00, CRN 0.00.
- **Huginn-0125:** AR window-divergence 0.69 with median first flip 5; LOOP 1.00 with median first flip 1. All five window fractions: AR 0.69, TF 0.00, LOOP 1.00, REPLAY 0.00, CRN 0.00.
- **SenseNova-Loop-9B:** AR window-divergence 1.00 with median first flip 24; LOOP 1.00 with median first flip 3. All five window fractions: AR 1.00, TF 0.00, LOOP 1.00, REPLAY 0.00, CRN 0.00.
- **Inkling-2-Mini:** AR window-divergence 1.00 with median first flip 94; LOOP 1.00 with median first flip 67. All five window fractions: AR 1.00, TF 0.00, LOOP 1.00, REPLAY 0.00, CRN 0.00.
- **Inkling-2-Mini-Base:** AR window-divergence 1.00 with median first flip 14; LOOP 1.00 with median first flip 2. All five window fractions: AR 1.00, TF 0.00, LOOP 1.00, REPLAY 0.00, CRN 0.00.

The Base checkpoint's main AR run has window divergence 1.00 and median first flip 14, consistent with the floor observed in its $r=0$ calibration. Its main results are reported for completeness, not as evidence for a calibrated divergence threshold.

TF, REPLAY, and CRN produce sustained token divergence in 0 of 18 trained model/mode cells. This is a stronger statement than saying that perturbations always decay: hidden states can separate substantially while the greedy token stream fails the sustained-window criterion.
Teacher forcing has zero window divergence in all five calibrated trained checkpoints, even though any-flip fractions are 100%, 94%, 69%, 100%, 100%. Within this protocol, sustained token divergence requires the corresponding own-token or closed-loop feedback rather than merely a propagated hidden-state difference.

The REPLAY control has zero window divergence in all five calibrated trained checkpoints, even though any-flip fractions are 94%, 100%, 100%, 100%, 100%. Within this protocol, sustained token divergence requires the corresponding own-token or closed-loop feedback rather than merely a propagated hidden-state difference.

The CRN control has zero window divergence in all five calibrated trained checkpoints, even though any-flip fractions are 100%, 100%, 100%, 100%, 100%. Within this protocol, sustained token divergence requires the corresponding own-token or closed-loop feedback rather than merely a propagated hidden-state difference.

The largest final readout distance among zero-window control cells is 15.58 in SenseNova-Loop-9B REPLAY. That case is a useful reminder that token-level window divergence and hidden-state separation are different measurements.
In LOOP mode, the geometric-mean within-token pass growth at $t=0$ ranges from 0.73 to 1.88; at the final token it ranges from 1.03 to 1.83. The first-to-last reference pass cosine ranges from 0.28 to 0.77. These are separate measurements: perturbation amplification compares rows, whereas pass cosine describes rotation of the unperturbed reference state.
The largest first-token LOOP pass growth is in Ouro-1.4B (1.88) and the smallest is in SenseNova-Loop-9B (0.73). Strong within-token amplification is therefore not necessary for closed-loop token divergence across these checkpoints.

### 6.1 Why the controls matter

The five modes separate four effects that are often conflated:

- **AR versus TF** asks whether changing the token stream is necessary for sustained divergence. If TF separates hidden states but does not flip tokens, the network still propagates the perturbation; it simply does not express it as a changed greedy output.
- **LOOP versus REPLAY** asks whether continuous feedback is necessary. REPLAY receives the same smooth embedding distribution as the unperturbed LOOP reference but does not close the loop through each row's own logits. A large LOOP/REPLAY difference therefore implicates feedback rather than merely the use of soft embeddings.
- **LOOP versus CRN** contrasts soft continuous feedback with common discrete token inputs.
- **Any-flip versus window-divergence** distinguishes isolated token changes from sustained output divergence.

These are mechanistic controls within the stated protocol. They do not identify a unique internal cause, because recurrent depth, attention cache, tokenization, and model architecture remain coupled.

### 6.2 Within-token amplification and pass-state dynamics

![Figure 12. Within-token pass amplification. The y-axis is median dh_pass(p)/dh_pass(0), with p=0 the first pass and the last point the final pass. Each curve is one feedback mode.](looped_report/figures/fig12_main_pass_amplification.png)

**Figure 12.** Perturbation distance across loop passes within one token, normalized to the first pass. This isolates amplification that occurs before a new token embedding is supplied.

![Figure 13. Layer-by-pass heatmap for LOOP mode at token 0. Color is log10 of the median perturbation distance over directions. Rows are probed physical layers; columns are loop passes.](looped_report/figures/fig13_main_layer_pass_heatmap.png)

**Figure 13.** Layer-by-pass response at the first generated token in LOOP mode. The heatmap shows where within-token separation appears across depth; it does not by itself locate a causal source. Blank cells indicate layers that were not executed or not captured at that pass, not zero distance.

![Figure 14. Reference pass-state rotation. Each point is the median cosine between consecutive reference pass states at a pass boundary. Values near one indicate similar direction; smaller values indicate rotation in hidden-state space.](looped_report/figures/fig14_main_ref_pass_cosine.png)

**Figure 14.** Reference hidden-state rotation across loop passes. The first-to-last cosine and norm growth are listed in Table 4b. A large rotation is compatible with iterative recomputation, but is not itself a divergence measure because these are unperturbed reference states.

### 6.3 Token diversity and terminal loops

![Figure 15. Reference-token diversity and terminal token-loop detection. Left: number of distinct argmax tokens out of T=400. Right: fraction of runs with an exact repeated terminal token sequence under the stated detector.](looped_report/figures/fig15_main_token_collapse.png)

**Figure 15.** Closed-loop feedback can reduce reference-token diversity and produce exact terminal token cycles. A detected loop is a property of the finite saved stream; it is not a proof of a stable attractor.

For Ouro models, the saved exit distributions provide an additional diagnostic: the mean absolute shift in expected exit-pass index between perturbed rows and the reference is reported in `main_summary.csv`. It is not used as a divergence criterion. The main experiment forces the total pass count, so exit probabilities should not be interpreted as actual variable-length decoding in these runs.

## 7. Trained weights versus random initialization

Every trained checkpoint was also run with architecture-matched random initialization, using the same five modes, calibrated radius, selected $R$, perturbation seed, and $T=250$, $K=8$. Random controls use `no_lp=true` and do not save reference-state trajectories, so their comparison is limited to token divergence and readout distances. The random weight draw itself was not separately seeded; each checkpoint therefore supplies one random-initialization control rather than a bitwise-reproducible ensemble.

### Table 5. Trained vs random-init, matched first 250 steps (window-diverged fraction)

| Model | AR tr/rand | TF tr/rand | LOOP tr/rand | REPLAY tr/rand | CRN tr/rand |
|---|---|---|---|---|---|
| Ouro-1.4B | 0.81 / 1.00 | 0.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Ouro-2.6B | 0.75 / 1.00 | 0.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Huginn-0125 | 0.69 / 1.00 | 0.00 / 0.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| SenseNova-Loop-9B | 1.00 / 1.00 | 0.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 0.75 |
| Inkling-2-Mini | 1.00 / 1.00 | 0.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Inkling-2-Mini-Base | 1.00 / 1.00 | 0.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |

![Figure 16. Trained versus random-initialization controls on the matched first 250 steps. Bars show window-diverged fractions for each mode.](looped_report/figures/fig16_main_rand_vs_trained.png)

**Figure 16.** Matched-horizon trained/random comparison. Equal divergence fractions do not imply equal hidden-state dynamics; random controls lack the saved pass-state probes.

- **Ouro-1.4B:** trained/random window fractions on the first 250 steps are AR 0.81/1.00, LOOP 1.00/1.00.
- **Ouro-2.6B:** trained/random window fractions on the first 250 steps are AR 0.75/1.00, LOOP 1.00/1.00.
- **Huginn-0125:** trained/random window fractions on the first 250 steps are AR 0.69/1.00, LOOP 1.00/1.00.
- **SenseNova-Loop-9B:** trained/random window fractions on the first 250 steps are AR 1.00/1.00, LOOP 1.00/1.00.
- **Inkling-2-Mini:** trained/random window fractions on the first 250 steps are AR 1.00/1.00, LOOP 1.00/1.00.
- **Inkling-2-Mini-Base:** trained/random window fractions on the first 250 steps are AR 1.00/1.00, LOOP 1.00/1.00.

Random initialization has higher matched-horizon window divergence in Ouro-1.4B AR, Ouro-1.4B TF, Ouro-1.4B REPLAY, Ouro-1.4B CRN, Ouro-2.6B AR, Ouro-2.6B TF, Ouro-2.6B REPLAY, Ouro-2.6B CRN, Huginn-0125 AR, SenseNova-Loop-9B TF, SenseNova-Loop-9B REPLAY, SenseNova-Loop-9B CRN, Inkling-2-Mini TF, Inkling-2-Mini REPLAY, Inkling-2-Mini CRN, Inkling-2-Mini-Base TF, Inkling-2-Mini-Base REPLAY, Inkling-2-Mini-Base CRN. This comparison is descriptive: random weights change the output distribution and internal dynamics together, so a higher or lower fraction is not attributed to a single training effect.
The Ouro random controls start near the imposed perturbation scale (Ouro-1.4B $dh(0)=47.33$ and median first flip 0; Ouro-2.6B $dh(0)=62.88$ and median first flip 0), so their saturated fractions should not be read as a like-for-like measure of trained-model stability.

Random initialization is a control for architecture and feedback mechanics, not a complete model of an untrained language model. It changes weight statistics, output distributions, attention patterns, and token quality simultaneously. The pretrained Inkling-Base checkpoint is reported separately and is not substituted for this control.

## 8. Recurrence-plot atlas and RQA summary

The delivered atlas contains **5,995 PNGs**, **1,015 catalog rows**, and **72 saved reference trajectories**; **162 PNGs** are copied into the curated folder. The analysis CSV contains 102 main/random/$R$-sweep rows and 80 calibration rows.

The full atlas is in `results/looped/rp_suite/`. Its root `README.md` defines the folder layout and formulas. Filenames include phase suffixes and calibration radii so that runs with the same model and mode do not collide. Calibration and random-control queues were run without saved reference states, so the atlas covers the main and $R$-sweep trajectories; calibration conclusions use the scalar CSVs rather than RPs.

- `01_reference_read/`: binary and continuous readout RPs for each saved reference trajectory.
- `02_pass_axis/`: pass-boundary RPs, adjacent-pass difference RPs, first-versus-last difference RPs, and pass CRPs.
- `03_layer_axis/`: hidden-layer RPs at the probed physical layers.
- `04_creative_comparisons/`: cosine-versus-Euclidean RPs, RR = 0.01/0.06/0.10 threshold sensitivity, token-event overlays, adjacent and all-pairs layer contrasts, and cross-mode comparisons.
- `05_remarkable_curated/`: selected token-event, first-versus-last-layer, and LOOP/REPLAY, AR/TF, LOOP/CRN examples.
- `06_catalog/`: the CSV catalog and exact PNG counts by folder.

![Figure 17. Readout-state RQA by feedback mode in the main runs. Blue: DET; light blue: LAM. Each value is computed on the reference trajectory of that model and mode.](looped_report/figures/fig17_rp_read_det_lam.png)

**Figure 17.** Readout DET and LAM by mode. These are descriptive recurrence statistics at fixed RR = 0.03, not chaos classifiers.

![Figure 18. Cross-mode Jaccard similarity of readout recurrence matrices. Only pairs computed by the atlas are filled; the diagonal is one by definition. Blank cells were not computed.](looped_report/figures/fig18_rp_mode_jaccard.png)

**Figure 18.** Cross-mode recurrence similarity. Higher Jaccard means the two modes place recurrences at similar pairs of token steps, after each trajectory is thresholded separately. AR/TF and LOOP/REPLAY reference rows are designed to receive matching input streams, so high overlap for those pairs is expected by construction and is not independent evidence of a shared mechanism.

![Figure 19. Layer-resolved median DET profiles for the main reference trajectories. The x-axis gives the actual probed physical-layer indices.](looped_report/figures/fig19_rp_layer_det.png)

**Figure 19.** Layer-resolved determinism of hidden-state recurrence. Profiles should be compared within a model because layer semantics differ across architectures.

![Figure 20. Pass-resolved median DET for the main reference trajectories. The x-axis is the within-token pass index, starting at zero.](looped_report/figures/fig20_rp_pass_det.png)

**Figure 20.** Pass-resolved recurrence determinism. A pass with no diagonal line of length at least two has DET = 0 under the implemented definition.

![Figure 21. Representative curated recurrence plots. Top left: Ouro-1.4B LOOP readout with first-flip overlay. Top right: Ouro-1.4B LOOP binary readout RP. Bottom left: Inkling-2-Mini LOOP readout with first-flip overlay. Bottom right: Ouro-1.4B LOOP versus REPLAY difference RP.](looped_report/figures/fig21_rp_curated_examples.png)

**Figure 21.** Examples from the curated atlas. Blue and red in difference plots mark recurrences unique to either mode; black marks shared recurrences. The full curated folder contains many more examples.

Main readout DET ranges from 0.41 to 0.63 in AR and from 0.26 to 0.98 in LOOP. These ranges are not a ranking of models: the trajectories have different token streams and each RP uses its own distance threshold. For Ouro-1.4B, the LOOP-versus-REPLAY readout Jaccard is 1.00 and CRP diagonal synchronization is 1.00; this compares recurrence structure, not raw hidden-state equality. The catalog also includes threshold-sensitivity and Euclidean-contrast plots so that the RR = 0.03 view can be checked against nearby choices.

The atlas is generated from saved float16 reference states, converted to float32 for distance calculations. Quantization in the saved states can affect very small distances. Threshold sensitivity plots are included so that conclusions do not rest on a single RR value.

## 9. Data recipe, files, and reproduction

### 9.1 Run directories

The experiment root is `results/looped/`. Each checkpoint has a tag:

| Tag | Meaning |
|---|---|
| `ouro14_fp32` | Ouro-1.4B, float32 |
| `ouro26_fp32` | Ouro-2.6B, float32 |
| `huginn_fp32` | Huginn-0125, float32 |
| `sensenova_bf16` | SenseNova-Loop-9B, bfloat16 |
| `inkling_bf16` | Inkling-2-Mini, bfloat16 |
| `inkling_base_bf16` | Inkling-2-Mini-Base, bfloat16 |

For a tag, the main modes are in `<tag>/p0/main/<mode>/`, random controls in `<tag>/rand/p0/main/<mode>/`, the radius sweep in `<tag>/p0/sweep/{ar,loop}/r<r>/`, the Inkling long-horizon sweep in `inkling_bf16/p0/sweep_lh/{ar,loop}/r<r>/`, and the loop-count sweep in `<tag>/p0/rsweep/R<R>/{ar,loop}/`.

Each run directory contains `meta.json` and `softloop.npz`. `meta.json` records the exact model path, family, dtype, random-initialization flag, prompt text and token length, $R$, default $R$, $r$, direction mode, seed, sample seed, temperature, steps, direction count, probed layers, and wall time.

### 9.2 Important NPZ fields

- `top1_rows`, `m_rows`, `ent_rows`, `fed_ids`: arrays with shape `[K+1,T]`; row 0 is the reference. Margins are top-1 minus top-2 logits; entropy uses natural logarithms.
- `flips`: `[K,T]`, with `flips[k,t] = top1_rows[k+1,t] != top1_rows[0,t]`.
- `dh_read`: `[K,T]`, readout-state L2 distance to the reference.
- `dh_pass`: `[K,R,T]`, pass-boundary readout-distance probes.
- `dh_lp`, `hn_lp`: `[K,n_layers,R,T]` and `[n_layers,R,T]`, raw layer-by-pass perturbation distances and reference norms.
- `h_ref_read`: `[T,D]`, reference final readout state, saved as float16.
- `h_ref_pass`: `[R,T,D]`, reference pass-boundary states.
- `h_ref_layers`: `[n_layers,T,D]`, reference hidden states at probed layers.
- `e_ref`: `[T,D]`, the embedding actually fed to the reference row at each step.
- `top1_ref`, `top2_ref`, `m_ref`, `ent_ref`: reference token and logit summaries.
- `exit_pdf_rows`, `exit_exp_rows`: Ouro exit diagnostics; placeholders for models without adaptive exits.
- `layers`, `R`, `r`, `dirs`, `steps`: scalar or small-array protocol fields.

Random-control runs set `no_lp=true` and `save_states=false`, so they do not contain the full layer/pass/reference-state arrays.

### 9.3 Reproduction commands

Run from the repository root after the GPU outputs have been copied to `results/looped/`:

```bash
python scripts/looped/calibration_fits.py
python scripts/looped/main_analysis.py
python scripts/looped/report_tables.py
python scripts/looped/generate_rp_suite.py \
  --runs-root results/looped --out results/looped/rp_suite \
  --phases main,rsweep,calib,calib_lh --workers 7
python scripts/looped/rp_summary.py
python scripts/looped/assemble_report.py
python scripts/build_looped_pdf.py
```

The calibration and main queues are in `scripts/looped/main_p0_*.jsonl` and `scripts/looped/main_rand_*.jsonl`; the calibrated settings are in `scripts/looped/main_config.json`. The GPU runner is `scripts/looped/run_main_chain.sh`. Ouro and Huginn were run with the Transformers 4.57.6 environment (`~/pyold.sh` on spark); SenseNova and Inkling used the Transformers 5.27.1 / PyTorch 2.14.1 environment (`~/LLM/venv`). The main GPU worker was a DGX Spark with 121 GB unified memory.

The first Inkling random-initialization smoke test exposed a dtype mismatch: the router computes in float32, while a blanket bfloat16 cast changed its weight. The loader now constructs random Inkling models with `_from_config(..., dtype=...)` and restores the modules that pretrained loading keeps in float32. The Inkling and Base random controls were rerun after this fix; spark logs are `inkling_rand_retry.log` and `inkling_only_rand_retry.log`.

To archive and copy the recurrence atlas:

```bash
python -m zipfile -c looped_rp_suite.zip results/looped/rp_suite
scp looped_rp_suite.zip spark:~/LLM/
```

On spark:

```bash
cd ~/LLM
unzip -q looped_rp_suite.zip -d rp_delivery
```

The report build copies the selected figures into `looped_report/figures/`, writes `looped_report/looped_report.html`, and prints it to `looped_report/looped_report.pdf` with a local Chromium browser. It does not overwrite the root `unified.md` or `unified.pdf`.

## 10. Limitations and claims that are not made

1. **One prompt.** All models use the same fixed prompt. Prompt-specific tokenization, length, and content can affect every measured quantity.
2. **Small direction samples.** The main comparison uses $K=16$; calibration often uses $K=8$. Fractions have coarse resolution and no confidence interval is inferred from independent directions.
3. **Finite horizons.** A row that does not window-diverge by $T$ is not proven stable. The Inkling $T=100$ versus $T=300$ comparison demonstrates this directly.
4. **Different calibration horizons.** Ouro-1.4B uses $T=300$, Inkling uses $T=100$ plus a $T=300$ check, and the other default sweeps use $T=150$. Cross-model thresholds are therefore not perfectly matched experiments.
5. **Different precision and architecture.** FP32 and bfloat16 models differ in more than recurrence depth. Radius is a full prompt-embedding norm and is not normalized by hidden width or model scale.
6. **Numerical floor.** bfloat16 roundoff and batch-dependent computation can produce nonzero divergence at $r=0$. The Base checkpoint is the clearest example. Its fitted threshold is not interpreted.
7. **Curve fits are descriptive.** BIC selects among a fixed library; it does not establish a mechanism. Six-point step-like curves can yield deceptively small standard errors. Approximate $r/r_c$ alignment is not exact universality.
8. **No Lyapunov exponent.** Hidden-state growth and recurrence statistics do not by themselves prove chaos. The report uses "divergence" for the measured finite-horizon separation and avoids claiming a positive Lyapunov exponent.
9. **RQA is trajectory-level.** Each RP describes one unperturbed reference sequence per model and mode. It does not summarize the perturbed ensemble, and high DET can arise from simple periodicity or repeated tokens.
10. **Random initialization is not a training ablation.** It changes many network properties at once. It is a useful control, but it does not isolate which aspect of pretraining causes a difference. The random weight draw was not separately seeded, so these controls are single draws rather than a reproducible distribution over initializations.
11. **Terminal loops are finite detections.** The detector requires a repeated tail within the saved horizon; it does not prove an infinite periodic orbit.
12. **No generated-text quality claim.** The study measures dynamics and token divergence, not usefulness, factuality, or reasoning quality of the generated text.

## 11. Bottom line

The calibrated AR experiments show a sharp, model-dependent perturbation threshold. Closed-loop soft-embedding feedback behaves differently: in the FP32 tests it reaches sustained token divergence even at very small radii where AR remains below the window criterion. Teacher forcing, replayed soft embeddings, and common random tokens separate hidden-state propagation from token feedback and show that isolated flips are not the same as sustained divergence. Loop count changes the response but does not produce a single monotonic rule across architectures. Finally, the bfloat16 floor and the Inkling horizon effect are essential qualifications: without them, a short or poorly calibrated run would give a misleading picture of stability.

All numerical claims in this report are tied to the saved CSVs, NPZ files, and generation scripts listed above. The recurrence atlas and its catalog are provided so that the visual and RQA statements can be inspected independently of the summary figures.
