"""Discrete vs continuous divergence: do the rows actually pick different tokens?

For every feedback rule we have
  top1_rows[k,t] : argmax token of row k at step t   (what greedy would emit)
  fed_ids[k,t]   : the token actually fed (hard-token modes only)
  dh[k,layer,t]  : ||h_k - h_ref|| at the same position

So we can separate:
  * DISCRETE divergence: fraction of steps where row k's argmax differs from the
    reference row's argmax (a token flip);
  * CONTINUOUS divergence: ||dh_t||/||dh_1|| with the same tokens.
"""
import numpy as np
import os
import json

MODELS = ["ds15", "qwen25", "qwen34", "phi", "mamba", "pythia", "randqwen"]
MODES = ["loop", "replay", "crn", "ind"]
rows = {}
for tag in MODELS:
    for mode in MODES:
        p = f"results/longloop/{tag}/T1.0/{mode}/softloop.npz"
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        t1 = z["top1_rows"].astype(np.int64)      # (B, T)
        dh = z["dh"][:, -1, :].astype(float)      # (B, T)
        B, T = t1.shape
        ref = t1[0]
        flip = (t1[1:] != ref[None, :])           # (B-1, T)
        a = dh[1:] / np.maximum(dh[1:, [1]], 1e-30)
        rows.setdefault(tag, {})[mode] = dict(
            flip_end=float(flip[:, int(0.8 * T):].mean()),
            flip_all=float(flip.mean()),
            dh_end=float(np.median(a[:, int(0.8 * T):])),
            dh_med=float(np.median(a[:, int(0.5 * T):int(0.8 * T)])),
            T=int(T), B=int(B))
print("%-9s %-6s %10s %10s %10s" % ("model", "mode", "flip_frac", "dh_end", "n"))
for tag, d in rows.items():
    print("---", tag)
    for mode, v in d.items():
        print("%-9s %-6s %10.3f %10.2f %10d" % (tag, mode, v["flip_end"], v["dh_end"], v["B"]))
json.dump(rows, open("analysis_update/pack_loop_flip_vs_dh.json", "w"), indent=1)
