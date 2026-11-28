# HANDOFF — chaos_llm_2026

Updated 2026‑11‑28 18:00 CET. Read this first, then `notebook/update.md` (report;
new material is appended in §P) and `writing/explanation2.md` (the PI's summary,
annotated with `//` comments).

---

## 1. What is running

**x11 (T4 15 GB)** — `scripts/queue_v4b_x11.sh`, log `results/v4b_x11.log`.
Order: (E0) top-k alignment probe **already done for 8 models**; (A) $T=1$,
**≥512 directions per model** (2–11 chunks each, 600 steps), loop+replay;
(B) prompts 2–4 for ds15/qwen34/phi, 256 dirs; (C) $T=2$ and $T=0.5$, 256 dirs;
(D) window-law runs (all layers, $W$=100 and 4096, 5 trained + 3 controls, 400 tokens);
(F) attention for the remaining models; (G) 3000-step retries at $K$=8.
≈ 18–20 h. Everything is resume-safe; a failure prints `FAILED` and moves on.

**Spark (GB10)** — `scripts/queue_v3_spark.sh`, log `results/v3_spark.log`.
$T=1$ with **512 directions** (8 chunks × 64, 1200 steps) for Qwen3-14B, DS-14B,
Qwen3.5-9B, Phi-4; then prompts, $T=2/0.5$, 3000-step, attention.
`queue_topk_spark.sh` waits and runs the probe on the 4 big models. ~30 h.

**Memory envelope on the T4 (measured, do not violate):**
KV cache $= \text{rows}\times\text{steps}\times\text{layers}\times 2\times\text{kv\_heads}\times\text{head\_dim}\times 2$ B.
At 600 steps: $K$=256 fits for 2‑kv-head models, $K$=48 only for Qwen3‑4B (8 kv heads),
$K$=64 for Phi‑4‑mini, $K$=128 for Qwen3.5‑2B (fp32). **256 dirs × 1200 steps does
not fit** — that was the first v3 failure (log `results/v3_x11.failed.log`).

---

## 2. Refresh the report

```
powershell -ExecutionPolicy Bypass -File scripts\refresh_report.ps1
```
Sync → figures → `notebook/update.pdf` → commit. Use `-SkipSync` to re-render only.
`analysis_update/sync_from_cluster.ps1 -Heavy` also pulls the multi-GB loop trees
(the default is the light set; the loop trees are ~1.5 GB now and made the plain
sync time out).

Per-analysis scripts: `pack_loop_core.py` (F2/F2b), `pack_loop_layers.py` (F2c/F2d),
`pack_loop_flips.py` (P3: discrete vs continuous divergence), `pack_loop_repetition.py`
(F4), `pack_loop_sampling.py` (F5), `pack_loop_tau_T.py` (F6), `pack_loop_prompts.py`
(F6b), `pack_align.py` (P4/P5: alignment with expanding directions), `pack_depth_story.py`
(B0/B0b/B5b/B7), `pack_window_staircase.py` (E5), `pack_attention3.py`, `pack_topk.py`.

`analysis_update/looputil.py` is the single source of truth for pairing: a **pair** is
a loop and a replay in the same directory; chunks of the same model/T are pooled
(the reference row is unperturbed, so the orbit is shared); **roots are never mixed**
(dtype/horizon differ); the root is chosen by most directions among those with
≥600 steps; layers come from `meta.json` and are matched by *number*. Layouts
supported: `<root>/<tag>/T1.0/...`, `<root>/<tag>/p1/k*/...`, `<root>/<tag>/<mode>/...`.

---

## 3. New results since the last handoff

* **Alignment with expanding directions (§P.5).** Random perturbations are
  1.3–1.9× more aligned with the top singular subspace than chance for the
  transformer LLMs, 3× for Mamba/Pythia, and **1.01× for the random control
  ($z=0.3$)** — significant but small. Alignment does **not** predict the next
  layer's growth ($\rho\in[-0.21,0.19]$, mixed signs) and does not drift with depth,
  because $\sigma_2/\sigma_1\approx0.9$–$1.0$: the block Jacobians are nearly
  degenerate, so there is no single expanding direction.
* **Discrete vs continuous divergence (§P.2).** Independent sampling flips 95–100%
  of tokens and jumps to $10^2$–$10^3$ in absolute $\|\delta h\|$ at $t=0$; the
  earlier "$O(1)$" was an artefact of normalising by $t=1$, which already contains
  the flip. CRN and replay flip 0% and decay. Only the soft loop climbs
  continuously from $10^{-2}$ to $10^2$–$10^3$.
* **Window law (§P.3).** It is a mask identity, verified on 106 windows (ds15),
  4 windows × 11 layers (qwen34, phi), and 5 models at $W$=100 with 8 layers, plus a
  $W$=4096 control. It cannot fail for a causal mask; what varies is whether the
  response stays above the numerical floor long enough to see the staircase.
* **Loop, 512 directions (§P.1/F2).** DeepSeek‑1.5B: $L_\infty\approx5.3$ nats from
  128 directions (800 steps) — the 8-direction value of 8.1 was a lucky sample.
  Multi-prompt spread is ±10–20% (7.9–9.0 nats for ds15), so the gain is a model
  property, not a prompt property.

---

## 4. Bugs found and fixed in this revision

* **`sl()` argument-order bug in `queue_v4_x11.sh`** (steps vs seed): the first v4
  launch ran with the prompt `"6001"` and never executed replays (loop and replay
  files were identical). Fixed; the broken log is `results/v4b_x11.broken.log`.
  **When editing these queue scripts, check the function signature against every
  call site — this cost an hour of GPU time.**
* `pack_loop_flips.py`: `t1[[0]][None, :]` produced a 3-D comparison; use `t1[:1]`.
* `pack_align.py`: the probe stores `align` at index $k-1$ (0, 2, 9), not 0,1,2.
* `run_topk.py`: a non-finite JVP in fp16 killed the whole run via
  `LinAlgError` in `svd`; now guarded, and the per-layer basis is skipped.
* `looputil.find_dirs`: the v4 layout `<tag>/p1/k*/` and the `longloop_v4` root were
  invisible; both added. The steps threshold is now 600.
* F3's green shading is finally gone (the earlier "fix" only changed the caption).

---

## 5. Next steps

1. **Refresh after the campaigns** — the loop figures will move to 512 dirs and the
   per-prompt/aggregate figures will fill in. `pack_loop_core` already picks the root
   with the most directions, so no code change is needed.
2. **Insert `pack_topk.png`** (§C mentions the measurement; P.5 has the alignment
   result but not the rotation-vs-$k$ figure). Add
   `![Fig. C3b](update_figures/pack_topk.png)` at the end.
3. **Per-prompt loop figures** for the 14B models (Spark round B) and the aggregate
   with the prompt as the error bar.
4. **Exact $\Sigma_p$** (never run), **dense 14B $r_*$** for Qwen3‑14B/DS‑14B,
   **Mamba rotation** (the probe handles Mamba's block interface).
5. **Qwen3.5-2B in the loop** — fp16 crashes in cuDNN, fp32 is in the v4 queue
   (128 dirs); its attention path also fails, so no attention panel for it.

---

## 6. Gotchas

- Qwen3.5‑2B: **fp32 only** on x11 (`venv311`).
- `layers` is in `meta.json`, not in the npz; some runs include layer 0 (identically
  zero for teacher forcing, nonzero in the loop).
- Ratios must be formed **per direction** before taking medians; never mix roots.
- CRLF: scp of a `.sh` re-introduces CRLF — write scripts with `newline="\n"` in
  Python before scp, or the remote bash fails with `$'\r'` errors.
- PowerShell quoting: `ssh host '...'` is literal; `tr -d "\r"` and nested `python -c`
  get mangled. Prefer a temp `.py`, or scp a launcher script (`scripts/launch_v4b.sh`).
- Killing a queue: kill the bash parent *and* the python child (`pkill -9 -f run_softloop`).
- **Do not kill other people's jobs on Spark** (~54 GB is theirs).
- The old `pack_loop_loglog_models.py` is superseded by `pack_loop_core.py`.
