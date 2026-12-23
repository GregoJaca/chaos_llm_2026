# Looped-LM expanded campaign: methods and reproduction

This note accompanies `looped_report.md` / `looped_report/looped_report.pdf`. It is intentionally separate from the figure-first report and from `unified.md` / `unified.pdf`.

## 1. Notation

- $t$: generated-token index.
- $N_{\mathrm{gen}}$: number of generated tokens.
- $T$: feedback temperature, following `main.tex`.
- $R$: recurrent passes used to evaluate one token.
- $r$: total L2 norm of the prompt-embedding perturbation.
- $K$: number of perturbed directions plus one unperturbed reference row.
- $a_t$: median readout response normalized at $t=1$.
- $m_t$: reference top-1 minus top-2 logit margin.

The addition $E+\widetilde U$ is performed in float32 and then cast to the model dtype. Across nonzero runs, 97% have $r_{\mathrm{eff}}/r$ within 1%; discrepancies are confined to ultrafine floor cases. Figures use $r$ and floor cases are flagged.

## 2. Generation modes

- **AR:** each row feeds its own argmax token embedding.
- **LOOP:** each row feeds $\sum_v \operatorname{softmax}(z_t/T)_v\Phi(v)$.
- **TF:** every row receives the reference argmax token.
- **Replay:** every row receives the reference saved embedding.

The deep campaign primarily uses AR and LOOP. TF and replay are discussed where the earlier `main.tex` results provide the matched comparison.

## 3. Original expanded grids

The earlier expanded campaign provides fine/ultrafine FP32 radius sweeps, matched bfloat16 Inkling trained/Base grids, prompt replication, temperature sweeps, and radius × $R$ maps. The master table is `results/looped_expanded/analysis/expanded_summary.csv`.

- Fine grids: $N_{\mathrm{gen}}=800$, $K=32$.
- Ultrafine grids: $N_{\mathrm{gen}}=800$, $K=16$.
- Matched Inkling bfloat16: $r\in\{0,10,30,100\}$, $R\in\{1,2,3,4,6\}$, prompts 0–1, $N_{\mathrm{gen}}=400$, $K=16$.
- Spark temperature grids: $N_{\mathrm{gen}}=800$, $K=16$.
- x11 companion grids use smaller $K$ and $N_{\mathrm{gen}}$ because of the T4 memory limit.

## 4. Exact trajectory continuation

`src/chaos_llm/looped/generate.py` now supports:

- `--save-cache`: writes `trajectory_cache.pt` containing the KV/recurrent cache, logits, absolute offset, prompt IDs, $R$, $r$, mode, temperature, seed, and prompt index.
- `--resume-from`: restores that state and continues at absolute position $P+\mathrm{offset}+t$.

The resume path verifies prompt IDs and all generation parameters. A 100-step segment plus a resumed 100-step segment was compared with an uninterrupted 200-step Inkling run. Responses, flips, tokens, margins, expected embeddings, hidden states, and pass responses matched bit-for-bit.

Long Inkling runs use $r=0.001$, $R=3$, $K=8$, prompt 0, seeds 7101, and $N_{\mathrm{gen}}=3200$ as 800 + 2400 steps. The Base LOOP continuation is split into 400-step chunks after a long single-segment retry stalled; each chunk resumes the exact cache from the previous chunk.

## 5. Dense recurrence-depth campaign

New dense $R$ sweeps test whether the earlier sparse maps hide transitions.

- Ouro-1.4B: $r=0.001$, $R=1,\ldots,12$, AR and LOOP, $N_{\mathrm{gen}}=600$, $K=4$ on x11.
- Ouro-2.6B: $r=0.001$, $R=1,\ldots,12$, AR and LOOP, $N_{\mathrm{gen}}=400$, $K=2$ on x11.
- Huginn-0125: $r=0.1$, $R=1,\ldots,16$, AR and LOOP, $N_{\mathrm{gen}}=800$, $K=8$ on spark.
- Selected $R=8$ regimes are continued to $N_{\mathrm{gen}}=3200$ with exact cache continuation.
- Ouro $R=8$ prompt replication uses prompts 1–4.
- Ouro-1.4B $R=6,7,8,9$ AR/LOOP runs at $N_{\mathrm{gen}}=1600$, $K=2$ test the neighborhood of the prompt-0 periodic transition. A $K=1$ retry is used after the $K=2$ queue exceeds the T4 memory limit.
- Ouro-1.4B $R=2,8$ AR/LOOP runs with `--save-all-rows` at $N_{\mathrm{gen}}=400$, $K=4$ measure the dimensionality and alignment of the perturbation subspace; $R=1,4,6$ complete the local transition map, and prompts 1–4 check generality.

All dense runs save reference readout states for PCA, return maps, recurrence, and periodicity analysis.

## 6. Layer localization

One-token runs save every physical layer with `--save-layers` and `no_lp=false`.

- Inkling trained/Base: $r\in\{0.001,30\}$, $R=3$, AR and LOOP, $K=8$.
- Ouro-1.4B and Ouro-2.6B: $r=0.001$, $R\in\{1,2,4,8\}$, AR and LOOP, $K=4$.
- Huginn: $r=0.1$, $R\in\{1,2,4,8\}$, AR and LOOP, $K=4$.

These runs localize pass-to-pass gain by physical layer rather than inferring it from final readout divergence.

## 7. Temperature geometry

Ouro temperature-geometry runs save reference states and token streams at $T\in\{0.5,1,2,4\}$ and $r\in\{0.001,0.01\}$.

- Ouro-1.4B: $N_{\mathrm{gen}}=600$, $K=4$ on x11.
- Ouro-2.6B: $N_{\mathrm{gen}}=600$, $K=4$ on spark after the T4 retry exceeded memory.

The analysis reports end-of-run entropy, EOS fraction, token-period match, $m_t/T$, state speed, and PCA participation ratio. Decoded token snippets are used only to identify the qualitative high-temperature fixed point.

A causal temperature-intervention queue resumes the same cache across $T=1\leftrightarrow2$ and $T=1\leftrightarrow0.5$ switches at step 600. `--resume-allow-temp-change` permits the intervention while preserving all other generation parameters. This tests whether the high-temperature fixed point is absorbing.

## 8. Dynamics metrics

- **Pooled PCA:** one basis per model is fit on the concatenated reference states across $R$ and mode, so panels share coordinates and axis limits.
- **Token period:** exact match score between the second half of the token stream and its lag-$p$ shift, maximized over $p\le64$.
- **Closure:** net PC1–PC3 displacement divided by total path length.
- **Return maps:** PC1$(t+\tau)$ versus PC1$(t)$ for $\tau\in\{1,6\}$.
- **RQA:** cosine recurrence plot at RR = 0.03, Theiler = 1; DET, LAM, and TT are descriptive.
- **Power-law descriptor:** binned log-log fit of $a_t$ versus $t$ over a finite pre-saturation interval. It is not an asymptotic Lyapunov exponent.
- **Local state maps:** exploratory kNN linear maps with shuffled-state controls. These are not used as stand-alone evidence in the final report.
- **Perturbation subspace:** PCA participation ratio, leading variance fraction, median cosine alignment between successive perturbation vectors, and median norm growth from `h_rows_read`.

## 9. Controls and artifacts

- Row 0 is the unperturbed reference.
- $r=0$ bfloat16 Inkling runs have nonzero initial readout separation and are floor-flagged.
- Random initialization changes both weights and output statistics; it is not a clean post-training ablation.
- Inkling-2-Mini-Base is the pretrained looped transformer released before post-training, not a random initialization.
- High-temperature EOS collapse is checked against random-initialization controls at the same $T$ and $r$.
- Prompt, seed, and direction-count replication are used to check robustness; the main figures emphasize replicated or mechanistically clear effects.

## 10. Reproduction

After pulling the expanded outputs into `results/looped_expanded/`:

```bash
python scripts/looped/expanded_analysis.py \
  --runs-root results/looped_expanded \
  --out-dir results/looped_expanded/analysis \
  --fig-dir results/looped_expanded/figures
python scripts/looped/deep_dynamics.py \
  --runs-root results/looped_expanded \
  --fig-dir results/looped_expanded/deep_figures
python scripts/looped/assemble_final_report.py
python scripts/looped/validate_final_report.py
```

The PDF builder protects both `$...$` and `\(...\)` / `\[...\]` math before Markdown conversion, then renders with KaTeX in headless Edge/Chrome. The source and PDF share the name `looped_report`.

No ZIP archive is produced.

During the final continuation wave, the Spark host became unreachable. All recovered Spark outputs through the dense Huginn sweep and trained Inkling \(R\)-sweep are included. Base Inkling \(R\)-sweep and long-\(R\) outputs that could not be recovered are excluded, not treated as zero.
