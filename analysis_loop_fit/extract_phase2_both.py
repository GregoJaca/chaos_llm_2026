"""Build BOTH phase2 datasets per model (L1600 all prompts, L3000 prompt 1)."""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_phase2"))
from summary import Summary  # noqa

OUT = os.path.join(HERE, "analysis_loop_fit", "data")
MODELS = {"DeepSeek-1.5B": "ds15", "Qwen2.5-3B": "qwen25", "Qwen3-4B": "qwen34",
          "Qwen3.5-2B": "qwen35", "Qwen3.5-9B": "qwen35_9b", "Phi-4-mini": "phi",
          "DeepSeek-14B": "ds14", "Qwen3-14B": "qwen314", "Phi-4": "phi4",
          "Mamba-130m": "mamba", "Pythia-410m": "pythia", "randQwen": "randqwen"}

S = Summary()
run_meta = {}
for key, m in S.metas.items():
    if "|" in key and m.get("kind") in ("loop", "replay_loop") and "host" in m:
        run_meta[key.split(":", 1)[1]] = m

store, manifest = {}, {}
for name, tag in MODELS.items():
    pairs = [m for m in S.runs(pair=True) if m.get("model") == tag and
             m.get("pair") == "loop_replay_loop" and
             abs(float(m.get("temp", -1)) - 1.0) < 1e-9 and
             float(m.get("mult", -1)) == 1.0 and int(m.get("paired", 0)) == 1]
    for campaign, long_pref in (("L1600", 0), ("L3000", 3000)):
        sel = [m for m in pairs if int(m.get("long", 0)) == long_pref]
        if not sel:
            continue
        acs, ars, prompts = [], [], []
        for pm in sel:
            ma, mb = run_meta.get(pm["run_a"]), run_meta.get(pm["run_b"])
            if ma is None or mb is None:
                continue
            A, B = S.arr(ma, "a_dir"), S.arr(mb, "a_dir")
            if A is None or B is None:
                continue
            n = min(A.shape[0], B.shape[0], pm.get("n_dirs", 10 ** 9))
            T = min(A.shape[1], B.shape[1])
            acs.append(np.asarray(A[:n, :T], float))
            ars.append(np.asarray(B[:n, :T], float))
            prompts.append(int(pm.get("prompt", 0)))
        if not acs:
            continue
        ac, ar = np.concatenate(acs, 0), np.concatenate(ars, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(np.maximum(ac, 1e-30)) - np.log(np.maximum(ar, 1e-30))
        ok = np.all(np.isfinite(lr), 1)
        ac, ar, lr = ac[ok], ar[ok], lr[ok]
        t = 1 + 8 * np.arange(lr.shape[1])
        if t[-1] > 2993:
            t = t[:375]
            ac, ar, lr = ac[:, :375], ar[:, :375], lr[:, :375]
        key = f"{name}__{campaign}"
        med, lo, hi = np.median(lr, 0), *np.percentile(lr, [25, 75], 0)
        medc, lo_c, hi_c = np.median(ac, 0), *np.percentile(ac, [25, 75], 0)
        medr, lo_r, hi_r = np.median(ar, 0), *np.percentile(ar, [25, 75], 0)
        store.update({key + "__t": t, key + "__lr": lr.astype(np.float32),
                      key + "__ac": ac.astype(np.float32), key + "__ar": ar.astype(np.float32),
                      key + "__med": med.astype(np.float32), key + "__lo": lo.astype(np.float32),
                      key + "__hi": hi.astype(np.float32), key + "__medc": medc.astype(np.float32),
                      key + "__loc": lo_c.astype(np.float32), key + "__hic": hi_c.astype(np.float32),
                      key + "__medr": medr.astype(np.float32), key + "__lor": lo_r.astype(np.float32),
                      key + "__hir": hi_r.astype(np.float32)})
        manifest[key] = dict(model=name, campaign=campaign, n_dirs=int(lr.shape[0]),
                             n_pairs=len(sel), prompts=sorted(set(prompts)),
                             tmax=int(t[-1]), med_end=float(med[-1]))
        print(f"{key:<24} dirs={lr.shape[0]:>4} pairs={len(sel):<3} prompts={sorted(set(prompts))} "
              f"L_end={med[-1]:+.2f}")

np.savez_compressed(os.path.join(OUT, "phase2_both.npz"), **store)
json.dump(manifest, open(os.path.join(OUT, "phase2_both_manifest.json"), "w"), indent=1)
print("wrote phase2_both.npz")
