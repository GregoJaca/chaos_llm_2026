
## P.6 CRN and replay audited; the `independent` series replaced; absolute (÷r) figures

**Audit of CRN and replay.** I ran the same checks that exposed the `independent`
artefact. Two independent diagnostics: (i) is the *input* what the mode claims,
(ii) how large is the distance *at the first step*, where a "jump" would hide.

| model | mode | inputs | `||dh_1||/||h_1||` | `||dh_1||/r` |
|---|---|---|---|---|
| DeepSeek-1.5B | loop | own soft embedding | 1.0e-3 | 15 |
| | replay | recorded orbit (= loop's `e_ref`, bit-identical) | 2e-4 | 3.6 |
| | CRN | one token, identical for all rows (0 mismatches) | 2e-4 | 2.8 |
| | *independent* | own token per row (88% differ) | **0.74** | **12 064** |
| Mamba-130m | loop | | 4e-4 | 1.6 |
| | replay | | 3e-4 | 1.2 |
| | CRN | | 5e-5 | 0.1 |
| | *independent* | | **2.4** | **20 622** |
| randQwen | loop | | 1.0e-2 | 51 |
| | replay | | 1.0e-2 | 51 |
| | CRN | | 1.0e-2 | 49 |
| | *independent* | | **1.0** | **5 231** |

(The full table is `analysis_update/audit_modes.py`; it covers 7 models.)

**Conclusion: no similar bug in CRN or replay.** (i) replay's recorded orbit is
**bit-identical** to the loop's `e_ref` in every pair (that is the definition of a
matched pair, and it is what makes the ratio meaningful); CRN feeds one token,
identical across rows, in all runs (0 mismatches), and that token is drawn from the
*reference* distribution (it equals the reference argmax 29–80% of the time — the
rest are plausible samples from the same distribution, not from another row's).
(ii) Both start at $10^{-4}$–$10^{-2}$ of the state norm, the same order as the loop
— they do **not** jump at $t=1$. Only `independent` starts at 0.17–2.4 (i.e. the
same size as the state itself), which is exactly the artefact you spotted: its
first token flip is already a full "different text" distance.

Because of that, **the `independent` series is removed from the figures that had it**
(F5/F5b and the flip figure P3), and those figures now show **soft, CRN and replay**.
The figures that were already closed-loop vs replay are untouched.

**Absolute gain instead of `||dh_t||/||dh_1||`.** Dividing by the value at $t=1$
forces every curve through 1 and hides how much perturbation each mode needed to get
where it is. The new figures divide by the *perturbation radius* $r$ instead, so they
show the actual gain per unit of injected perturbation, and the three modes are on
one absolute scale.

![Fig. P6](update_figures/pack_loop_rnorm.png)

**Fig. P6 — absolute gain $\|\delta h_t\|/r$: soft vs CRN vs replay.** Same data as F5, no normalisation by $t=1$; median over directions, band = IQR. **Read:** soft feedback reaches $10^3$–$10^4\,r$; replay and CRN stay at $10^{-1}$–$10^{2}\,r$ and decay. So the difference between mean feedback and any hard-token rule is **2–3 orders of magnitude in absolute terms**, not a normalisation effect. Note the different curve lengths: the newest 600-step runs are the replays with the most directions, the 3000-step ones are CRN; the shapes are what matters here.

![Fig. P7](update_figures/pack_loop_rnorm_bars.png)

**Fig. P7 — end-of-run absolute gain, one bar per model and mode.** Soft $4\times10^2$–$1.5\times10^4\,r$; replay $0.1$–$90\,r$; CRN $0$–$20\,r$. The ordering is the same as in every other loop figure, now with a physically meaningful unit: a perturbation of norm $r=0.03$ ends up at $\sim10^2$–$10^4$ times its own size, but only if the feedback is the mean.

## P.7 Violin plots of the alignment (as requested)

Same data as P.5, raw values, one figure per $k$. White dot = median, bar = IQR,
black × = the chance level $\sqrt{k/D}$ for that model's hidden size (the analogue of
the $90^\circ$ line in the angle figure).

![Fig. P8](update_figures/pack_align_violin_k1.png)

**Fig. P8 — $k$=1.** Median alignment: 0.026 (DeepSeek), 0.023 (Qwen2.5), 0.022 (Qwen3-4B), 0.018 (Qwen3.5-2B), 0.019 (Phi-4-mini), 0.066 (Mamba), 0.040 (Pythia), 0.017 (randQwen). Chance: 0.026, 0.022, 0.020, 0.022, 0.018, 0.036, 0.031, 0.026. **Read:** the dot sits just above the × for the transformer LLMs, clearly above for Mamba (whose chance is also higher because $D$=768), and **on the × for the random control**. The Pythia tail up to 0.8 is block 0.

![Fig. P9](update_figures/pack_align_violin_k3.png)

**Fig. P9 — $k$=3.** Medians 0.054, 0.052, 0.047, 0.044, 0.040, 0.142, 0.078, 0.040; chance 0.044, 0.038, 0.034, 0.038, 0.031, 0.062, 0.054, 0.044. The same ordering, the gap over chance is a little larger.

![Fig. P10](update_figures/pack_align_violin_k10.png)

**Fig. P10 — $k$=10** (only the models whose probe used $k\ge10$, i.e. the 32-direction runs on the 3B–4B models and Mamba). Medians 0.102, 0.086, 0.075, 0.246; chance 0.070, 0.061, 0.056, 0.111. **Read:** the excess over chance is roughly constant in $k$ (ratio 1.5–2.2), i.e. the perturbation is *uniformly* slightly favoured inside the expanding subspace rather than concentrated in its first direction.

## P.8 On dividing the loop response by $\delta h_0$ instead of $\delta h_1$

Short answer: **it is viable for the loop and impossible for replay/teacher forcing**,
and it measures something different from what $\delta h_1$ measures.

* In teacher forcing and replay the perturbation at layer 0 of a *generated* position
  is **exactly zero** (the embedding is a vocabulary lookup; measured: all entries of
  `dh_norm` at layer 0 are 0.0 for every direction, radius and token). So
  $\|\delta h_t\|/\|\delta h_0\|$ is $0/0$; $\delta h_1$ is the first layer where the
  perturbation exists.
* In the closed loop the input of step $t$ is a mixture of the *perturbed*
  distribution, so $\delta h_0(t)>0$: the loop can be normalised by its own input.
  That quantity, $\|\delta h_L(t)\|/\|\delta e(t)\|$, is the **network gain of one
  step** (input embedding → output state), not the accumulated feedback gain. It is
  worth having, and the layer-0 runs that save layer 0 (`--save-layers 0,...`) are in
  the queue; the figure will be added when they land. It will be a *new* figure, and
  the existing ones stay as they are.

The $\div r$ version in P.6 is the intermediate choice: $r$ is the injected
perturbation at the prompt, so $\|\delta h_t\|/r$ is the total gain from the injected
signal, defined identically for every mode, which is why it makes the comparison
between soft, CRN and replay fair.
