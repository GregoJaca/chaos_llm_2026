"""Replace the stored reference-embedding samples in a summary file by the
cosine they are used for, so the summary stays small enough to copy.

    python scripts/phase2/fp_cos.py results/phase2_summary/spark.npz
"""
import json
import os
import sys

import numpy as np


def main(path):
    d = os.path.dirname(path)
    host = os.path.splitext(os.path.basename(path))[0]
    z = np.load(path, allow_pickle=True)
    arrs = {k: z[k] for k in z.files}
    metas = json.load(open(os.path.join(d, host + ".json")))

    def run_arr(rid, field):
        k = rid + "|" + field
        if k in arrs:
            return arrs[k]
        for kk in arrs:
            if kk.endswith(":" + k):
                return arrs[kk]
        return None

    n = 0
    for pid, m in metas.items():
        if "pair" not in m:
            continue
        ea = run_arr(m.get("run_a", ""), "e_fp")
        eb = run_arr(m.get("run_b", ""), "e_fp")
        if ea is None or eb is None:
            continue
        k = min(len(ea), len(eb))
        a, b = ea[:k].astype(float), eb[:k].astype(float)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        with np.errstate(all="ignore"):
            c = (a * b).sum(1) / np.where(den > 0, den, np.nan)
        arrs[pid + "|ref_cos"] = np.float32(np.nanmedian(c))
        n += 1

    keep = {k: v for k, v in arrs.items() if not k.endswith("|e_fp")}
    np.savez_compressed(path, **keep)
    print("wrote", path, "cos pairs", n, "size", os.path.getsize(path) / 1e6, "MB")


if __name__ == "__main__":
    main(sys.argv[1])
