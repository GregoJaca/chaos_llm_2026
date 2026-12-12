"""Build clean pooled datasets from the phase2 summary (newest campaign).

For each model at T=1, mult=1:
  * use every matched loop/replay_loop pair (paired==1, same seed/reference orbit)
  * pool all prompts and chunks of one campaign (long=3000 when available,
    otherwise long=0 / 1600 tokens); the 1600 campaigns have all prompts
  * per-direction log ratio L(t) = log(a_closed/a_replay), token time t=1+8i
  * also keep the closed-loop and replay per-direction curves

Outputs analysis_loop_fit/data/phase2.npz and phase2_manifest.json.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_phase2"))
from summary import Summary  # noqa

OUT = os.path.join(HERE, "analysis_loop_fit", "data")
os.makedirs(OUT, exist_ok=True)

MODELS = {"DeepSeek-1.5B": "ds15", "Qwen2.5-3B": "qwen25", "Qwen3-4B": "qwen34",
          "Qwen3.5-2B": "qwen35", "Qwen3.5-9B": "qwen35_9b", "Phi-4-mini": "phi",
          "DeepSeek-14B": "ds14", "Qwen3-14B": "qwen314", "Phi-4": "phi4",
          "Mamba-130m": "mamba", "Pythia-410m": "pythia", "randQwen": "randqwen"}

S = Summary()
# map run id -> metadata entry
by_run = {}
for key, m in S.metas.items():
    rid = m.get("run_a")
    # loop/replay metadata keys look like host:root|model|prompt|kind|...
    k = key.split(":", 1)[1] if ":" in key else key
    by_run.setdefault(k, m)
run_meta = {}
for key, m in S.metas.items():
    if "|" in key and m.get("kind") in ("loop", "replay_loop"):
        rid = key.split(":", 1)[1]
        run_meta[rid] = m

store = {}
manifest = {}

for name, tag in MODELS.items():
    # choose campaign: longest horizon with at least one paired run
    pairs = [m for m in S.runs(pair=True) if m.get("model") == tag and
             m.get("pair") == "loop_replay_loop" and
             abs(float(m.get("temp", -1)) - 1.0) < 1e-9 and
             float(m.get("mult", -1)) == 1.0 and int(m.get("paired", 0)) == 1]
    for long_pref in (3000, 0):
        sel = [m for m in pairs if int(m.get("long", 0)) == long_pref]
        if sel:
            break
    if not sel:
        print("NO PAIRS", name)
        continue

    # reconstruct per-direction arrays from the referenced loop/replay runs
    acs, ars = [], []
    prompts = []
    for pm in sel:
        ra, rb = pm["run_a"], pm["run_b"]
        ma, mb = run_meta.get(ra), run_meta.get(rb)
        if ma is None or mb is None:
            continue
        A = S.arr(ma, "a_dir")
        B = S.arr(mb, "a_dir")
        if A is None or B is None:
            continue
        n = min(A.shape[0], B.shape[0], pm.get("n_dirs", 10 ** 9))
        T = min(A.shape[1], B.shape[1])
        acs.append(np.asarray(A[:n, :T], float))
        ars.append(np.asarray(B[:n, :T], float))
        prompts.append(int(pm.get("prompt", 0)))
    if not acs:
        print("NO ARRAYS", name)
        continue
    # all chunks/prompts have the same saved grid (8 tokens)
    ac = np.concatenate(acs, 0)
    ar = np.concatenate(ars, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(np.maximum(ac, 1e-30)) - np.log(np.maximum(ar, 1e-30))
    ok = np.all(np.isfinite(lr), 1)
    ac, ar, lr = ac[ok], ar[ok], lr[ok]
    t = 1 + 8 * np.arange(lr.shape[1])

    med = np.median(lr, 0)
    lo, hi = np.percentile(lr, [25, 75], 0)
    medc = np.median(ac, 0)
    lo_c, hi_c = np.percentile(ac, [25, 75], 0)
    medr = np.median(ar, 0)
    lo_r, hi_r = np.percentile(ar, [25, 75], 0)

    key = name
    store[key + "__t"] = t.astype(np.float64)
    store[key + "__lr"] = lr.astype(np.float32)
    store[key + "__ac"] = ac.astype(np.float32)
    store[key + "__ar"] = ar.astype(np.float32)
    store[key + "__med"] = med.astype(np.float32)
    store[key + "__lo"] = lo.astype(np.float32)
    store[key + "__hi"] = hi.astype(np.float32)
    store[key + "__medc"] = medc.astype(np.float32)
    store[key + "__loc"] = lo_c.astype(np.float32)
    store[key + "__hic"] = hi_c.astype(np.float32)
    store[key + "__medr"] = medr.astype(np.float32)
    store[key + "__lor"] = lo_r.astype(np.float32)
    store[key + "__hir"] = hi_r.astype(np.float32)
    manifest[name] = dict(tag=tag, campaign=("L3000" if int(sel[0].get("long", 0)) else "L1600"),
                          n_dirs=int(lr.shape[0]), n_pairs=len(sel),
                          prompts=sorted(set(prompts)), tmax=int(t[-1]),
                          med_end=float(med[-1]))
    print(f"{name:<14} {manifest[name]['campaign']:<6} dirs={lr.shape[0]:>4} "
          f"pairs={len(sel):<3} prompts={sorted(set(prompts))} "
          f"tmax={t[-1]:<5} L_end={med[-1]:+.2f}")

np.savez_compressed(os.path.join(OUT, "phase2.npz"), **store)
json.dump(manifest, open(os.path.join(OUT, "phase2_manifest.json"), "w"), indent=1)
print("wrote phase2.npz")
