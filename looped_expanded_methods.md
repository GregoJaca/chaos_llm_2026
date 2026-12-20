# Expanded looped-LM campaign: methods and reproduction

This note accompanies `looped_report_final.md`. It is intentionally separate from the figure-first report.

## 1. Why the campaign was expanded

The first report often selected the first radius that already produced full window divergence. That answered “can it diverge?” but not “can it diverge slowly?” The expanded campaign therefore adds:

- \(r=0\) runs to measure the numerical/batch floor directly;
- fine logarithmic radius grids below the original calibrated radii;
- \(T=800\) and \(K=32\) for the primary fine sweeps;
- FP32 reruns of SenseNova and Inkling to test whether the bf16 floor hides slower dynamics;
- radius × loop-count grids with saved pass/layer states;
- matched Inkling trained/Base runs at identical \(r\), \(R\), prompt, and horizon;
- prompt replication at low radii.

## 2. Fine radius sweeps

Configuration: `scripts/looped/expanded_config.json`. Queues: `scripts/looped/fine_<tag>.jsonl`.

For each checkpoint, the sweep runs AR and LOOP at every listed radius with prompt 0, temperature 1.0, perturbation seed 7101, \(T=800\), and \(K=32\). These runs use `no_lp=true` and `save_states=false`; pass-boundary distances are still saved, but full layer/reference-state arrays are not.

| Tag | Precision | R | Radii |
|---|---|---|---|
| `ouro14_fp32` | FP32 | 4 | 0, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1 |
| `ouro26_fp32` | FP32 | 4 | 0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3 |
| `huginn_fp32` | FP32 | 4 | 0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100 |
| `sensenova_fp32` | FP32 | 2 | 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3 |
| `inkling_fp32` | FP32 | 3 | 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100 |
| `inkling_base_fp32` | FP32 | 3 | 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100 |

Output: `<tag>/p0/fine_r/r<r>/{ar,loop}/`.

### 2b. Ultrafine radii near the float32 resolution limit

The first positive Ouro-1.4B radius, \(3\times10^{-5}\), still produced 93.75% LOOP window divergence by \(T=50\). A second grid therefore probes smaller radii where float32 addition and recurrent amplification compete. These runs use \(T=800\), \(K=16\), prompt 0, AR and LOOP, with `no_lp=true` and `save_states=false`.

| Tag | Ultrafine radii |
|---|---|
| `ouro14_fp32` | 1e-11, 3e-11, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 1e-6, 1e-5 |
| `ouro26_fp32` | 1e-11, 3e-11, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 1e-7, 1e-6, 3e-6, 1e-5, 3e-5 |
| `huginn_fp32` | 1e-8, 1e-6, 1e-4, 1e-3 |
| `sensenova_fp32` | 1e-5, 1e-4, 3e-4 |
| `inkling_fp32` | 1e-5, 1e-4, 3e-4 |
| `inkling_base_fp32` | 1e-5, 1e-4, 3e-4 |

Output: `<tag>/p0/ultrafine_r/r<r>/{ar,loop}/`.

## 3. Radius × loop-count grids

Configuration: `scripts/looped/stage2_config.json`. Queues: `scripts/looped/rR_<tag>.jsonl`.

- Ouro-1.4B: \(r\in\{0.001,0.01,0.1,1\}\), \(R\in\{1,2,4,8\}\).
- Ouro-2.6B: \(r\in\{0.001,0.01,0.1,3\}\), \(R\in\{1,2,4,8\}\).
- Huginn-0125: \(r\in\{0.1,1,10,100\}\), \(R\in\{2,4,8,16\}\).

All use prompt 0, \(T=400\), \(K=16\), AR and LOOP, with full layer/pass/reference-state saving.

Output: `<tag>/p0/rR/r<r>/R<R>/{ar,loop}/`.

## 4. Matched Inkling trained/Base grid

Queues: `scripts/looped/match_inkling_bf16.jsonl` and `scripts/looped/match_inkling_base_bf16.jsonl`.

- Checkpoints: trained Inkling-2-Mini and pretrained Inkling-2-Mini-Base.
- Precision: bfloat16, matching the original main campaign.
- Radii: 0, 10, 30, 100.
- Loop counts: 1, 2, 3, 4, 6.
- Prompts: 0 and 1.
- Modes: AR and LOOP.
- Horizon: \(T=400\); directions: \(K=16\).
- Full layer/pass/reference-state saving.

Output: `<tag>/p0/match/r<r>/R<R>/p<prompt>/{ar,loop}/`.

The Base checkpoint is not a random initialization. It is a separate pretrained checkpoint and is treated as a matched negative control.

## 5. Multi-prompt low-radius replication

Queues: `scripts/looped/mp_<tag>.jsonl`.

Prompts 1 and 2 are run at low radii for Ouro-1.4B, Ouro-2.6B, Huginn-0125, SenseNova-Loop-9B, Inkling-2-Mini, and Inkling-2-Mini-Base. All use \(T=800\), \(K=16\), AR and LOOP, with `no_lp=true` and `save_states=false`.

Output: `<tag>/p0/mp/r<r>/p<prompt>/{ar,loop}/`.

## 6. LOOP feedback-temperature sweep

After the radius result showed that even \(r=10^{-10}\) can be strongly amplified in LOOP mode, a third stage varies feedback temperature. Lower temperature makes the expected embedding closer to a token embedding; higher temperature makes it smoother. The sweep holds radius and \(R\) fixed and uses \(T=800\), \(K=16\), prompt 0, LOOP only.

- Ouro-1.4B: \(r\in\{0.001,0.01,0.1\}\).
- Ouro-2.6B: \(r\in\{0.001,0.01,0.1\}\).
- Huginn-0125: \(r\in\{0.1,1,10\}\).
- Temperatures: 0.05, 0.1, 0.25, 0.5, 1, 2, 4.

Output: `<tag>/p0/temp_sweep/T<temp>/r<r>/loop/`.

The Ouro temperature and radius × \(R\) queues are executed on the idle x11 Tesla T4 to run in parallel with spark. Because of the T4's 16 GB memory, the x11 companion queues use \(K=8\), \(T=500\) for Ouro-1.4B temperature runs, and more conservative \(K=4\), \(T=400\) / \(T=300\) settings for Ouro-2.6B. The spark queues retain the larger \(K=16\), \(T=800\) / \(T=400\) settings for the models that remain on spark.

## 7. Metrics

- **Any flip:** at least one argmax-token difference from the unperturbed row.
- **Window divergence:** at least one 50-step window containing 25 or more flips.
- **First flip:** first step with an argmax-token difference.
- **Window completion:** first step at which a trailing 50-step window contains 25 flips. This is the latency used in the expanded figures.
- **Horizon-resolved fraction:** the same window criterion applied to prefixes of length 50, 100, 200, 400, and 800.
- **Readout distance:** median over directions of the L2 distance between each perturbed readout state and the unperturbed row at the same step.
- **Effective radius:** actual L2 norm of the embedding difference after casting to the model embedding dtype. Runs generated after this diagnostic was added save it as `r_eff`.
- **Response signature:** a short hash of the saved `dh_read` and `flips` arrays. Identical signatures across radii flag unresolved response plateaus; those radii are not interpreted as distinct dynamical regimes.
- **Floor flag:** set when a run has token divergence but either \(dh(0)=0\) or an effective radius below \(10^{-14}\). Such runs are excluded from slow-regime selection when cleaner radii are available.
- **Pass growth:** geometric mean over pass boundaries of the median per-direction ratio \(dh_{\mathrm{pass}}(p+1)/dh_{\mathrm{pass}}(p)\).
- **Reference RQA:** cosine recurrence plot, RR = 0.03, Theiler = 1; DET and LAM are computed on the unperturbed reference trajectory.

## 8. Reproduction

After pulling the expanded outputs into `results/looped_expanded/`:

```bash
python scripts/looped/expanded_analysis.py \
  --runs-root results/looped_expanded \
  --out-dir results/looped_expanded/analysis \
  --fig-dir results/looped_expanded/figures
python scripts/looped/final_analysis.py \
  --runs-root results/looped_expanded \
  --summary results/looped_expanded/analysis/expanded_summary.csv \
  --fig-dir results/looped_expanded/final_figures
python scripts/looped/expanded_rp_figures.py \
  --runs-root results/looped_expanded \
  --summary results/looped_expanded/analysis/expanded_summary.csv \
  --fig-dir results/looped_expanded/final_figures
python scripts/looped/assemble_final_report.py
python scripts/looped/validate_final_report.py
```

GPU runners: `scripts/looped/run_expanded_chain.sh`, `scripts/looped/run_stage2_chain.sh`, and `scripts/looped/run_stage3_chain.sh`. Logs on spark: `~/LLM/looped_runs/expanded_chain.log`, `~/LLM/looped_runs/stage2_chain.log`, `~/LLM/looped_runs/stage3_chain.log`, and `~/LLM/looped_runs/stage4b_chain.log`. Companion x11 logs are under `~/LLM/looped_runs_x11/stage6.log` through `stage14.log`.

## 9. Final campaign additions

The final report adds three data waves:

1. **Spark expanded chain:** fine/ultrafine FP32 sweeps for all six checkpoints, plus matched bfloat16 Inkling trained/Base grids.
2. **Spark stage 2:** radius × \(R\) grids for Ouro-2.6B and Huginn, plus prompt replication at low radii for all checkpoints.
3. **x11 companion queues:** Ouro temperature sweeps over prompts 0–4, seed replication at selected slow cells, extra \(R=3,5,6,7\) grids, temperature × \(R=2\) interaction, and prompt replication of the radius threshold.

The x11 queues use smaller direction counts and horizons because of the T4's 16 GB memory. Ouro-1.4B temperature runs use at most \(T=500\), \(K=8\); Ouro-2.6B companion runs use at most \(T=400\), \(K=4\), with the most memory-intensive grids reduced further. Failed x11 jobs are not silently treated as zero-divergence runs; they are absent from the analysis CSV.

A final x11 control queue uses `--random-init --init-seed 7101` for Ouro-1.4B and Ouro-2.6B at selected slow-regime cells. The seed fixes the random weight draw; the control is still not a clean training ablation because random weights change the output distribution and internal dynamics together. Ouro-2.6B random-init and prompt-radius retries use \(T=200\), \(K=2\) after the larger queues reached the T4 memory limit. A final x11 queue repeats the selected random-initialization controls with independent random-weight seeds 7102 and 7103 on prompts 0 and 1.

A final Spark queue independently repeats selected Ouro temperature cells with \(K=16\): \(T=400\) for Ouro-2.6B and \(T=500\) for Ouro-1.4B. These `temp_confirm` runs test whether the x11 small-\(K\) regimes replicate with more perturbation directions. A final Spark seed-replication queue repeats the resolved Inkling FP32 \(r=0.001\) trained/Base AR and LOOP cells with perturbation seeds 7102 and 7103. A final x11 seed-replication queue tests the high-temperature suppression boundary with seeds 7102 and 7103 on prompts 0 and 1. Companion x11 queues complete the Ouro-2.6B temperature grid on prompts 1 and 2, so all five prompts are available for the full temperature/radius grid. The x11 \(R=2\) queues are also completed over the full temperature/radius grid, allowing a direct \(R=2\) versus \(R=4\) comparison rather than a three-temperature slice. Ouro-1.4B and Ouro-2.6B prompts 1 and 2 are additionally run over the full \(R=2\) temperature/radius grid to separate loop-count effects from prompt effects.

## 10. Relation to `writing/Chaos_in_LLM/main.tex`

The earlier manuscript established the AR/TF/replay/closed-loop comparison in standard Transformers and Mamba. The looped-model campaign reuses the same perturbation and window-divergence definitions and adds recurrence depth \(R\), feedback temperature \(\theta\), precision, prompt, and checkpoint as independent controls.

The direct comparisons in the final report are:

- **AR threshold crossing:** `main.tex` linked greedy divergence to low-margin tokens. The looped models show the same threshold-like behavior, but the threshold moves with horizon, prompt, precision, and \(R\).
- **Closed-loop saturation:** `main.tex` found saturation in high-margin regimes. The new margin-regulation figure tests the same mechanism in selected slow looped-model runs.
- **Finite-scale growth:** the final report uses \(\log S/t_S\) with the same definition as `main.tex`, but only as a finite-horizon diagnostic.
- **Random control:** `main.tex` used a randomly initialized Transformer. The new study uses the pretrained Inkling Base checkpoint and finds a different, checkpoint-specific contrast; it is not treated as equivalent to random initialization.
- **Recurrence:** DET/LAM and phase portraits remain descriptive. No high-DET or periodic RP is promoted to evidence of chaos.

## 11. Interpretation limits

- One fixed prompt is no longer the only evidence, but the prompt set is still small.
- FP32 reruns remove bfloat16 roundoff as a confound but do not make architectures or training histories identical.
- Radius is the total prompt-embedding L2 norm and is not normalized by hidden width.
- Window divergence is a finite-horizon token-level criterion, not a Lyapunov exponent.
- High RQA determinism can arise from simple periodicity and is not a chaos label.
- The expanded campaign is designed to locate useful dynamic regimes, not to force every model into the same critical radius.
