
---

# P. Addendum (28 Nov)

Everything below is new: either a figure that was generated but never inserted, a
methodological detail that was not explained well enough, or a correction. The
sections above are left as they were, except for figure files that were recomputed
in place.

## P.1 Attention for every model (the figures you could not find)

They were generated but never referenced, so they were missing from the PDF. Here
they are, at the end as requested.

![Fig. P1](update_figures/pack_attention_layers.png)

**Fig. P1 — prompt-attention mass, every saved layer, one panel per model ($W$=100).** y-axis: fraction of the attention at generated position $t$ that lands on prompt tokens, per layer. **Read:** the mass stays near 1 until $t\approx W-P$ and then drops to 0 at the window edge; the deepest layer stays highest and the earliest drops first. The random control is the flat one. **Why it is not very interesting:** (i) only four models had data when this was made, (ii) the shape is dominated by the mask (it *must* go to zero when the last prompt token leaves the window), and (iii) the layer ordering is the same as every other layer-resolved figure. The v4 campaign is filling in the missing models; the file will update itself.

![Fig. P2](update_figures/pack_attention_collapse.png)

**Fig. P2 — the same data against $t/W$.** (a) DeepSeek at four windows: the curves **collapse** onto one line once the axis is normalised by the window, which is the non-trivial part (it says the model's own attention decay is scale-free in the window). (b) all models with data, last layer. (c) best fit of three candidates. **Fit:** a stretched exponential $A\exp(-(t/(Wx_0))^\beta)+c$ wins for every trained model, with $\beta=1.7$ (DeepSeek), $2.9$ (Qwen2.5), $6.8$ (Phi-4-mini) — i.e. the prompt is held and then dropped sharply — while the random control has $\beta=0.74$, a smooth decay. Full numbers in `pack_attention_fits.json`.

## P.2 What CRN and independent sampling actually are (method details)

You asked for the exact recipe and for a bug check. Here it is.

**Setup.** Each run is a batch of $K+1$ sequences processed in parallel:

* **row 0** is the *reference*: the prompt embeddings are unperturbed;
* **rows $1\ldots K$** are $K$ perturbation directions: identical prompt, with a different sparse perturbation of total norm $r$ added to the prompt embeddings.

A **step** is one generated position (one forward pass). There is no "row = layer" anywhere.

```
E = embed(prompt)                      # (P, d)
E[1:] += r * direction_k               # perturb only rows 1..K
for t in 0..T-1:
    z = model(history)[:, -1, :]       # (K+1, V) logits
    p = softmax(z / T)                 # T = 1.0 in every run here; never 0
    fed[t+1] = RULE(p, t)              # <-- the only difference between modes
```

| mode | RULE |
|---|---|
| soft (closed loop) | $e_k=\sum_v p_k(v)E_v$ — row $k$ feeds **its own expected embedding** |
| replay | $e_k=e_{\rm ref}[t]$ — the reference row's recorded input (feedback removed) |
| CRN | draw **one** token $v^\*$ from $p_0$ (the *reference* row) and feed $E_{v^\*}$ to **every** row |
| independent | each row draws its own $v_k\sim p_k$ and feeds $E_{v_k}$ |
| teacher forcing (A1) | pre-recorded greedy token ids, identical for all rows |

So: **CRN is not soft** — it feeds a hard one-hot token, and that token is chosen once, from the reference distribution. **Independent is ordinary sampled generation** at the same $T=1$.

**How $\delta h$ is measured.** $\delta h_t^{(\ell)}=\|h^{(\ell)}_{\rm pert}(t)-h^{(\ell)}_{\rm ref}(t)\|_2$: Euclidean norm of the difference between the perturbed row's hidden state and the reference row's hidden state **at the same layer and the same generated position**. It is not a distance between different positions or different layers. Plots use $\|\delta h_t\|/\|\delta h_1\|$ (ratio to the same row's value at $t=1$) or $\|\delta h_t\|/\|h_t\|$ (relative to the state), and for the loop $a_{\rm closed}/a_{\rm replay}$ is taken **per direction** and only then summarised.

**Your puzzle: why doesn't sampled generation explode?** It does — at the token level — and the metric was hiding it. The new figure separates the two kinds of divergence.

![Fig. P3](update_figures/pack_loop_flips.png)

**Fig. P3 — discrete vs continuous divergence, all four feedback rules, $T=1$, 3000 steps.** (a) fraction of generated positions where a row's greedy token differs from the reference row's greedy token; (b) the two divergence measures against each other; (c) **absolute** $\|\delta h_t\|$, median over rows, on a log scale. **Read:**
* **independent**: **95–100% of tokens differ from the reference from $t=0$** — the trajectories do diverge fully, exactly as you expected — and the absolute distance jumps immediately to $10^2$–$10^3$. What does *not* grow is the *ratio* $\|\delta h_t\|/\|\delta h_1\|$, because $\|\delta h_1\|$ is already that large: the first token flip happened at $t=0$, so normalising by $t=1$ absorbs the entire jump and leaves a flat curve at $O(1)$. That is a normalisation artefact of the ratio, not a physics statement.
* **replay and CRN**: 0% flips (replay by construction; CRN because every row receives the same sampled token), and the distance *decays* to $10^{-3}$–$10^{-1}$.
* **soft loop**: 29–98% flips and the distance grows continuously from $10^{-2}$ to $10^2$–$10^3$ over ~100 steps.

So the correct comparison is the **absolute** one (panel c): independent sampling and the soft loop end up at the same order of magnitude, but independent sampling *arrives there in one step* (a token judgement call), while the soft loop *climbs there continuously* from a 0.03-norm perturbation. The "instability" claim is about the climb, not about the final distance. This is also why the earlier statement "independent stays at $O(1)$" was misleading: it is $O(1)$ *relative to its own first step*, and $10^2$–$10^3$ in absolute units.

**Bug check.** I verified: CRN has exactly 0 token mismatches; replay has 0; independent has 95–100%; the reference row is unperturbed in every run; the same `--seed` gives the same probe directions in loop and replay; the loop and the replay of a pair share the recorded orbit. No bug: the sampled runs really do diverge, and the figure now shows it in absolute units.

**Do we compare with non-looped generation?** Yes — the whole D series is teacher-forced (A1), and "replay" is its soft-token analogue. They are the non-looped baselines.

## P.3 The sliding-window law: how much evidence, and against controls

Short answer: **the flush time is a mask identity, and it was verified exactly wherever it was measurable; it is not a statistical law that could fail for some model.** The long version:

* **Derivation.** A generated token's input embedding is unperturbed (layer 0, exactly zero). The perturbation can only reach position $t$ through attention over *earlier* positions that are (i) perturbed and (ii) still inside the mask. The perturbed prompt positions end at $p_{\rm last}$, so layer 1 loses the signal when the window no longer contains any of them: $t^*_1=W-P+p_{\rm last}$. Repeating the argument one layer up gives $t^*_\ell=t^*_1+(\ell-1)(W-1)$: each layer needs a *full window* of memory because the perturbation at layer $\ell$ can be carried by the previous token's layer $\ell-1$ state.
* **What was tested.** (i) DeepSeek-1.5B, **106 windows** $W=60$–$265$, 7 layers, 200 tokens: residual exactly 0 to the token (E1); (ii) Qwen3-4B and Phi-4-mini, 4 windows × 11 layers, same law with their own $p_{\rm last}$ (E1b); (iii) **five** small models at $W=100$ with 8 layers each (E5), where the staircase lands on the predicted $t^*_\ell$; (iv) a $W$=4096 control where no staircase exists inside the run.
* **What is running now.** The v4 campaign is generating the same all-layer $W$=100 / $W$=4096 pairs for the three controls (Mamba, Pythia, random transformer) and for the remaining models, 400 tokens each, so the control comparison will be complete rather than partial.
* **Why it was hard to see in some models.** The staircase is visible only while the response is above the numerical floor. DeepSeek-1.5B and Phi-4-mini keep a large enough response for layers 1–3 to be visible; in the other small models the layer-1 response has already decayed to the floor by $t\approx 100$, so layers 2 and 3 flush into noise. The 14B runs used no window ($W$=4096/0), so they show token-to-token stripes instead of steps. None of that contradicts the law; it is a dynamic-range issue.
* **What would falsify it.** A model whose response at layer 1 stays nonzero after *every* perturbed prompt position has left the window. We have never seen that; if it happened it would mean the perturbation is carried by the unperturbed generated tokens, which cannot happen in a pure feed-forward pass over a fixed token stream.

## P.4 Corrections to earlier text

1. **Rotation and the fixed direction (Fig. C3 and the `explanation2.md` comment).** My sentence "trained models rotate less than random, and the consequence is that a fixed vector cannot follow the rotating optimal direction" was backwards in its logic. Correct version: **less rotation makes it easier** for a fixed vector to follow; trained models (78–87°) do rotate *less* than the random control (89°), so a fixed direction retains slightly *more* of the per-block gain in trained models. The reason a fixed vector still does not see the per-block $\sigma_{\max}$ is that even 78° is nearly orthogonal — most of the alignment is lost at every block, trained or not. Rotation is therefore a *second-order* effect here, not the explanation of the limited growth; the limited growth is simply that $\|J_\ell v\|\approx1$ for a random $v$ (Fig. B1b). The correct quantitative statement is the ratio between the gain of a fixed direction and $\sigma_{\max}$, which is what B1b/B1c show.
2. **Fig. F0d from the previous revision** (the first per-model log-log loop figure) is restored in the appendix below, as requested.
3. **Figure numbering changed** between revisions (F9 → F12 etc.). I have not reverted it, and from now on new material goes at the end.

![Old F0d](update_figures/pack_loop_loglog_ds15.png)

**Old F0d (restored) — the first log–log closed-vs-replay figure for DeepSeek-1.5B.** 3000 steps, 8 directions, no smoothing of the percentiles. Superseded by **F2b** (`pack_loop_ds15.png`, 128 directions, per-direction ratio, zero-offset fit), but kept here because you asked for it back.

