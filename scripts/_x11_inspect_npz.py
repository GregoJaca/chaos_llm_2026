import glob, json, os
import numpy as np

samples = []
for pat in [
    "/u0/grego/LLM/rp_extracted/paired_ar/ds15/*.npz",
    "/u0/grego/LLM/rp_extracted/paired_loop_replay/ds15/*.npz",
    "/u0/grego/LLM/rp_extracted/paired_sampling/ds15/*.npz",
    "/u0/grego/LLM/rp_extracted/pooling_ensembles/ds15/*.npz",
    "/u0/grego/LLM/rp_extracted/tf_extra/*.npz",
    "/u0/grego/LLM/rp_extracted/softloop_existing/qwen35/*.npz",
    "/u0/grego/LLM/rp_extracted/ar_existing/ds15/*/*.npz",
]:
    fs = sorted(glob.glob(pat))
    print("===", pat, "n=", len(fs))
    for f in fs[:2]:
        d = np.load(f, allow_pickle=True)
        print(" FILE", os.path.basename(f), "keys=", d.files)
        for k in d.files:
            a = d[k]
            if a.ndim >= 1 and a.size < 20:
                print("   ", k, "=", a)
            else:
                print("   ", k, getattr(a, "shape", None), getattr(a, "dtype", None))
        if "meta_json" in d.files:
            try:
                print("   META", json.loads(str(d["meta_json"].item())) if d["meta_json"].shape == () else d["meta_json"])
            except Exception as e:
                print("   META raw", d["meta_json"], e)
