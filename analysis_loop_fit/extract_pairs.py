"""Save one median log-ratio curve per matched pair (prompt/chunk), for aggregation studies."""
import os, sys, json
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
    for i, pm in enumerate(pairs):
        ma, mb = run_meta.get(pm["run_a"]), run_meta.get(pm["run_b"])
        if ma is None or mb is None:
            continue
        A, B = S.arr(ma, "a_dir"), S.arr(mb, "a_dir")
        if A is None or B is None:
            continue
        n = min(A.shape[0], B.shape[0], pm.get("n_dirs", 10 ** 9))
        T = min(A.shape[1], B.shape[1])
        ac = np.asarray(A[:n, :T], float)
        ar = np.asarray(B[:n, :T], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(np.maximum(ac, 1e-30)) - np.log(np.maximum(ar, 1e-30))
        ok = np.all(np.isfinite(lr), 1)
        lr, ac, ar = lr[ok], ac[ok], ar[ok]
        key = f"{name}|{pm.get('prompt')}|{pm.get('chunk')}|{pm.get('long',0)}|{i}"
        t = 1 + 8 * np.arange(lr.shape[1])
        med = np.median(lr, 0)
        medc = np.median(ac, 0)
        medr = np.median(ar, 0)
        store[key + "__t"] = t
        store[key + "__med"] = med.astype(np.float32)
        store[key + "__medc"] = medc.astype(np.float32)
        store[key + "__medr"] = medr.astype(np.float32)
        manifest[key] = dict(model=name, prompt=int(pm.get("prompt", 0)),
                             chunk=int(pm.get("chunk") or 0),
                             long=int(pm.get("long", 0)), n_dirs=int(lr.shape[0]),
                             tmax=int(t[-1]), L_end=float(med[-1]))
np.savez_compressed(os.path.join(OUT, "pairs.npz"), **store)
json.dump(manifest, open(os.path.join(OUT, "pairs_manifest.json"), "w"), indent=1)
print("pairs:", len(manifest))
