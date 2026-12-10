"""Extract matched-pair closed/replay curves for every model and campaign root.

Outputs (in analysis_loop_fit/data):
  curves_<root>.npz : per model, per-direction log-ratio and medians for every root
  manifest.json     : provenance (paths, n directions, steps)
Also prints a compact QC table: fraction of finite entries, directions with
anomalously small |dh(t=1)|, and late-time ratio spread.
"""
import os
import sys
import glob
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_update"))
from looputil import model_tags, find_dirs, loop_path, replay_path  # noqa

OUT = os.path.join(HERE, "analysis_loop_fit", "data")
os.makedirs(OUT, exist_ok=True)

MODELS = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Qwen3.5-9B",
          "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Phi-4", "Mamba-130m",
          "Pythia-410m", "randQwen"]

# campaign root hierarchy: newer/bigger first (only used for labels)
ROOT_ORDER = ["longloop_v4", "longloop_v3b", "longloop_v3", "longloop", "softloop"]

manifest = {}
for name in MODELS:
    dirs = find_dirs(model_tags(name), "T1.0")
    by_root = {}
    for d in dirs:
        pl, pr = loop_path(d), replay_path(d)
        if not os.path.exists(pl) or pr is None:
            continue
        rel = os.path.relpath(d, HERE).replace("\\", "/")
        root = rel.split("/")[1]
        by_root.setdefault(root, []).append((d, pl, pr))

    for root, items in sorted(by_root.items()):
        acs, ars, paths = [], [], []
        for d, pl, pr in items:
            zl = np.load(pl, allow_pickle=True)
            zr = np.load(pr, allow_pickle=True)
            ac = zl["dh"][:, -1, :].astype(np.float64)
            ar = zr["dh"][:, -1, :].astype(np.float64)
            n = min(ac.shape[-1], ar.shape[-1])
            ac, ar = ac[:, :n], ar[:, :n]
            with np.errstate(divide="ignore", invalid="ignore"):
                ac = ac / ac[:, [1]]
                ar = ar / ar[:, [1]]
            ok = np.all(np.isfinite(ac), 1) & np.all(np.isfinite(ar), 1)
            acs.append(ac[ok])
            ars.append(ar[ok])
            paths.append(os.path.relpath(pl, HERE).replace("\\", "/"))
        ac = np.concatenate(acs, 0)
        ar = np.concatenate(ars, 0)
        L = max(ac.shape[1], ar.shape[1])
        def pad(a):
            out = np.full((a.shape[0], L), np.nan)
            out[:, :a.shape[1]] = a
            return out
        ac, ar = pad(ac), pad(ar)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(np.maximum(ac, 1e-30)) - np.log(np.maximum(ar, 1e-30))
        med_c = np.nanmedian(ac, 0)
        med_r = np.nanmedian(ar, 0)
        med_lr = np.nanmedian(lr, 0)
        lr_lo, lr_hi = np.nanpercentile(lr, [25, 75], 0)
        lr_lo2, lr_hi2 = np.nanpercentile(lr, [10, 90], 0)
        key = f"{name}|{root}"
        manifest[key] = dict(model=name, root=root, n_dirs=int(ac.shape[0]),
                             steps=int(L), paths=paths,
                             n_pairs=len(items))
        # accumulate into one dict and save once at the end
        globals().setdefault("_STORE", {}).update({
            key + "__ac": ac.astype(np.float32),
            key + "__ar": ar.astype(np.float32),
            key + "__lr": lr.astype(np.float32),
            key + "__medc": med_c.astype(np.float32),
            key + "__medr": med_r.astype(np.float32),
            key + "__medlr": med_lr.astype(np.float32),
            key + "__lr25": lr_lo.astype(np.float32),
            key + "__lr75": lr_hi.astype(np.float32),
        })
        print(f"{name:<14} {root:<14} n={ac.shape[0]:>4} steps={L:<5} "
              f"medlr_end={med_lr[-1]:+.2f}  late spread(IQR)="
              f"{np.nanmedian(lr_hi[-50:] - lr_lo[-50:]):.2f}")

# one compressed archive
np.savez_compressed(os.path.join(OUT, "curves.npz"), **_STORE)
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
print("\nwrote", os.path.join(OUT, "curves.npz"), "with", len(_STORE), "arrays")
