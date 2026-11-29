# Recurrence-plot suite (LLM hidden-state trajectories)

One PNG per recurrence plot, organised by layer, generation mode, model, and analysis type.
The full suite contains **2,386 PNGs** (1,971 catalogued records) spanning many models
(DeepSeek 1.5B, Qwen2.5, Qwen3.4, Qwen3.5, Phi, Mamba 130M/370M/790M, Pythia 410M,
random-weight Qwen controls) and generation modes (autoregressive, teacher-forced,
closed soft loop, replay, CRN/IND, PECs). First and last layer are in **separate folders**.

## Folder guide

| Folder | What is in it |
|---|---|
| `00_methodology/` | **Start here.** `README.md` answers the reviewer's recurrence-rate / threshold question in plain language, with 5 figures (`fig1`–`fig5`), the sweep data (`methodology_metrics.csv`, `methodology_summary.json`, `methodology_data.npz`). |
| `01_first_layer/<mode>/<model>/` | Single recurrence plots of the **first** transformer layer for every trajectory. |
| `02_last_layer/<mode>/<model>/` | Same plots for the **last** layer. |
| `03_truncated_pre_loop/{first_layer,last_layer}/` | The same trajectories cut at the detected loop onset, so repetition does not dominate the plot. |
| `04_creative_comparisons/` | Ambitious comparisons, see below. |
| `05_remarkable_curated/` | A curated selection (~76 plots) covering the diversity of phenomena; copies only, originals remain in place. |
| `06_data_for_pdf/` | `rp_catalog.json` / `.csv` (one row per plot with all RQA metrics) and bit-packed `rp_packed_cache.npz` for lossless PDF re-export later. |

## Creative comparisons (`04_creative_comparisons/`)

- `loop_vs_replay_diff/` — difference recurrence plot: black where a **closed-loop** trajectory
  recurs and white where a **replay** trajectory recurs (and vice-versa). Shows how much of the
  loop's structure is explained by replaying the same tokens.
- `loop_vs_replay_crp/` — cross-recurrence plot: dots where a loop state at step *i* matches a
  replay state at step *j*. Diagonal alignment means the two processes visit states in the same order.
- `loop_vs_replay_jrp/` — joint recurrence plot: dots where *both* processes recur at the same
  (i, j); the intersection of the two individual plots.
- `loop_vs_replay_dist_diff/` — signed distance-difference map (loop distance minus replay distance).
- `perturbed_vs_unperturbed/` — difference RPs for teacher-forced and sampled trajectories with
  a prompt perturbation, plus the signed distance difference. Answers: where does the
  perturbation change the recurrence structure?
- `first_vs_last/` — difference RP between the last and first layer of the same trajectory.
- `tf_tangent_residual/` — recurrence plots of the teacher-forced tangent/residual trajectory.
- `crn_vs_ind/` — comparing correlated vs independent-noise conditions.
- `fan_adaptive/` — adaptive (fan) thresholding instead of a global quantile.
- `continuous_maps/` — continuous distance maps instead of binary black/white plots.

## Reading a single plot

Axes are token/step indices *i* (y) and *j* (x); a black dot at (i, j) means those two steps had
similar hidden states. A solid main diagonal is trivial (each state matches itself) and is
removed from the statistics with a Theiler window. Diagonal lines *off* the main diagonal mean
the same sequence of states repeats; vertical/horizontal lines mean the state stalls (typical of
loops). The title/subtitle of each PNG reports N (trajectory length), RR (recurrence rate), ε
(distance threshold), and the DET / LAM / TT recurrence-quantification metrics.

## Method in one paragraph

States are compared with **cosine distance**, the plot is thresholded at a fixed **recurrence
rate** (quantile threshold, RR = 0.05), and a Theiler window of 1 removes the trivial diagonal.
This combination was chosen because the reviewer's question was investigated explicitly: a
sweep over RR = 0.005–0.20 and a cosine-vs-Euclidean comparison show the conclusions are
unchanged across the whole range (details in `00_methodology/README.md`). Every PNG is a
stand-alone figure; the catalog carries the exact parameters and metrics for re-export.
