"""Turn a run_softloop run into the big-model npz that the depth-relative figure
reads (cache.BIG schema: dh_med/dh_lo/dh_hi, norm_h0, layers, ...).

    python scripts/phase2/make_depth_big.py --run results/phase2/qwen35_9b/... --tag inter
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="inter")
    ap.add_argument("--name", default="Qwen3_5_9B")
    ap.add_argument("--out", default="/home/grego/LLM/chaos_llm_2026/results_big_small")
    args = ap.parse_args()

    z = np.load(os.path.join(args.run, "softloop.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(args.run, "meta.json")))
    dh = z["dh"].astype(np.float32)          # (dirs, layers, T)
    hn = z["h0n"].astype(np.float32)         # (layers, T)
    med = np.median(dh, axis=0)
    lo, hi = np.percentile(dh, [25, 75], axis=0)
    layers = np.asarray(meta.get("layers") or range(dh.shape[1]), dtype=np.int32)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"big_{args.name}_{args.tag}.npz")
    np.savez(out,
             radii=np.asarray([float(meta.get("r", 0.0))]),
             layers=layers,
             dh_med=med, dh_lo=lo, dh_hi=hi, norm_h0=hn,
             rel_med=med / np.maximum(hn, 1e-30),
             prompt_len=int(meta.get("prompt_len", 0)),
             window=int(meta.get("window", 0)),
             n_dirs=int(dh.shape[0]), n_layer=int(dh.shape[1]),
             T=int(dh.shape[2]))
    print("wrote", out, "dirs", dh.shape[0], "layers", len(layers), "T", dh.shape[2])


if __name__ == "__main__":
    main()
