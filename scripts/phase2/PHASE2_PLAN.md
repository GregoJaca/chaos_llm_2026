# Phase 2: high-value trajectory-divergence data (Dec 3-7, 2026)

Goal: fill the gaps that matter for the paper's central claims, without new
models and without disturbing the running `rsweep` campaign.

## What already exists (and is thin)
- `results/long2`: 12 models, prompt 1 only, 1600 tokens, 128 dirs.
  Four modes: AR (argmax feedback), closed soft loop (T=1), teacher forcing,
  **replay of the AR orbit** (not the closed-loop orbit), 64 dirs.
- `results/rsweep`: radius ladder, AR for all 12 models; closed loop only for
  some. No matched replays on x11; spark has AR-orbit replay at m4/m16.
- Old `results/softloop*`: closed loop and **matched** replay, but only 600
  steps and 8-32 directions, one prompt.

## Gaps addressed here
1. **Matched closed-loop replay at long horizon.** `long2` replay feeds the
   *AR* reference embeddings (cos ~0.02-0.09 with the soft-loop reference, and
   ~0.003x norm for randQwen). The paper's loop/replay ratio needs a replay of
   the *closed-loop* reference `e_ref`, as in the old 600-step campaign, but at
   1600 steps / 128 dirs / 12 models.
2. **Prompt generality of the four-mode long-horizon matrix.** All long2
   results are prompt 1. Add prompts 2-5 (x11) and 2-7 (spark).
3. **Radius dependence of the controls.** AR replay and matched loop replay at
   m = 2,4,8,16; teacher forcing at the same r and the *same directions* as the
   AR ladder (seed 7100+c), so the signed-threshold prediction can be tested
   across r.
4. **Closed-loop r ladder where it is missing** (randQwen all r; qwen34/phi/
   pythia at m4/m16) with matched replay, for L_inf/tau vs r.
5. **Longer horizon (3000) for slow/non-saturating models** (randQwen, ds15,
   and all four large models) and **temperature sweep** (T=0.35/0.5/2) at
   1600 steps / 128 dirs.
6. **CRN sampling control at 1600 steps** (old data only 600 steps / 8 dirs).
7. **Higher direction count** (512) for AR on the two 14B models with censored
   or near-saturated fractions (ds14, qwen314).

## Protocol
- Same protocol as long2/rsweep: dense Gaussian prompt perturbation of total
  norm r, 1600 generated tokens, W=4096, one in-batch reference row.
- Directions: seed 7100+c (same as rsweep) for new runs; seed 7000+c only when
  replaying the existing long2 prompt-1 loop (so directions match exactly).
- AR / loop / TF: 128 directions (64 for qwen34/phi only if inherited from
  rsweep ladder). Replays: first 64 directions, same chunk seeds.
- Every run skips if its `softloop.npz` exists and retries once, so the
  supervisor can restart after a crash without losing work.

## Layout
`results/phase2/<tag>/p<k>/<mode>/...`
- p1 = interstellar (prompts.txt); p2..p7 = prompts_long2.txt lines 1..6.
- Modes: `T0/argmax`, `T1.0/loop`, `T1.0/replay_loop` (matched soft reference),
  `T1.0/replay_ar` (AR reference), `T1.0/crn`, `TF`.
- Ladders: `p1/rsweep/m<mult>/{T1.0/replay_ar,TF,T1.0/loop,T1.0/replay_loop}`.
- Temperature: `p1/T<T>/loop`, `p1/T<T>/replay_loop`.
- Long: `p1/long3000/T1.0/{loop,replay_loop}`.
- Extra directions: `p1/k512/T0/argmax`.

## Ordering / budget
x11 (~76 h after rsweep): p1 matched replay + CRN; AR p2-p4; loop p2-p4;
TF/replay p2-p4; randQwen + missing loop ladders; AR replay/TF r-ladder;
T sweep; 3000-step runs.  Expected ~75 h.
spark (~74 h after rsweep): p1 matched replay + CRN; AR/loop/TF/replay p2-p7;
loop/AR replay r-ladder; TF r-ladder; T sweep; 3000-step runs; 512-dir AR.
Expected ~69 h.

Both queues are front-loaded with the most paper-critical data, so a truncated
run still leaves complete AR/loop panels and the matched replay control.
