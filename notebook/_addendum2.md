
## P.5 Do perturbations align with the expanding directions?

This was the open question from the last message. The data are new: `run_topk.py`
computes, for every saved layer, the top-$k$ **left singular subspace** of the block
Jacobian $J_\ell$ (subspace iteration, JVPs only) and the fraction of the actual
perturbation that lies inside it, for 8–32 independent directions and two tokens.

For a *random* direction in $D$ dimensions the expected fraction inside a $k$-dim
subspace is $\sqrt{k/D}$; we also build the exact null by simulating random unit
vectors, so the significance is a $z$-score over 264–3264 samples.

![Fig. P4](update_figures/pack_align_levels.png)

**Fig. P4 — alignment with the top-$k$ subspace, per layer.** Dashed = chance level ($\sqrt{k/D}$, drawn for $D=2048$; the $z$-scores below use each model's own $D$). **Read:** every trained model sits **above** chance, and the ordering is informative:

| model | $k$=1 measured / chance | ratio | $z$ |
|---|---|---|---|
| Mamba-130m | 0.091 / 0.030 | **3.06** | 131 |
| Pythia-410m | 0.077 / 0.025 | **3.07** | 54 |
| Qwen3-4B | 0.030 / 0.016 | 1.88 | 68 |
| Qwen2.5-3B | 0.030 / 0.017 | 1.72 | 55 |
| Phi-4-mini | 0.024 / 0.015 | 1.65 | 49 |
| DeepSeek-1.5B | 0.031 / 0.020 | 1.53 | 15 |
| Qwen3.5-2B | 0.023 / 0.017 | 1.29 | 7 |
| **randQwen** | 0.021 / 0.020 | **1.01** | **0.3** |

The same pattern holds for $k=3$ (1.3–2.8×) and $k=10$ (1.5–2.4×). **The random control is exactly at chance** ($z=0.3$), which is the strongest possible check that the excess is a property of trained weights and not of the estimator.

**But the excess is small and, crucially, it does not grow with depth.** The per-layer curves are flat: a perturbation does not progressively migrate into the expanding subspace as it goes up the stack. Whatever alignment it has, it has at the layer where it was injected.

![Fig. P5](update_figures/pack_align_growth.png)

**Fig. P5 — does that alignment buy anything?** (a) Spearman $\rho$ between the alignment at layer $\ell$ and the growth $\|\delta h_{\ell+1}\|/\|\delta h_\ell\|$ through the next block, per model and per $k$; the permutation test shuffles alignment *within each layer*, 400 permutations. $\rho$ is between $-0.21$ and $+0.19$ with **mixed signs** — there is no consistent relation. (b) $\sigma_2/\sigma_1$ of the block Jacobian per layer: it is **0.9–1.0** everywhere except block 0 of Mamba. The block Jacobians are nearly degenerate over their top singular values.

**The answer to your question.** A random perturbation placed in the residual stream *is* slightly more aligned with the expanding subspace than chance — 1.3–1.9× for the transformer LLMs, ~3× for Mamba/Pythia, exactly 1.0 for the random control — and the effect is statistically overwhelming ($z$ up to 130). **But it does not align progressively, and the alignment does not predict growth**, because there is no single expanding direction to align with: $\sigma_1\approx\sigma_2\approx\dots\approx\sigma_{10}$ within each block. The per-block gain of a fixed vector is therefore $\approx1$, the per-block $\sigma_{\max}\approx1.3$–$1.4$ is only reachable by a direction tailored to that block, and the perturbation never becomes that direction. This closes the loop with §B: the *absolute* growth of $\delta h$ is not the perturbation climbing the singular spectrum; it is carried by the state's own growth, and the *relative* growth stays near 1.

**Caveat.** The alignment is measured against the *left* singular subspace of the block Jacobian at the reference state, i.e. the directions that block amplifies. A different (equally defensible) choice is the subspace that maximizes the *next-layer* growth after the residual connection; the two coincide only in the linearised picture. The result that alignment does not predict growth is robust to the $k$ chosen (1, 3, 10) and to the model.
