"""Recompute the reference-orbit cosine for each pair straight from the run
npz files and store it in the summary, without keeping embeddings.

    python scripts/phase2/ref_cos_direct.py results/phase2_summary/x11.npz
"""
import json
import os
import sys

import numpy as np


def cos_med(a, b):
    n = min(len(a), len(b))
    a = np.asarray(a[:n], np.float64)
    b = np.asarray(b[:n], np.float64)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(all="ignore"):
        c = (a * b).sum(1) / np.where(den > 0, den, np.nan)
    return float(np.nanmedian(c))


def main(path):
    d = os.path.dirname(path)
    host = os.path.splitext(os.path.basename(path))[0]
    z = np.load(path, allow_pickle=True)
    arrs = {k: z[k] for k in z.files}
    metas = json.load(open(os.path.join(d, host + ".json")))

    def find(rid):
        if rid in metas:
            return metas[rid]
        for k, m in metas.items():
            if k == rid or k.startswith(rid + "@"):
                return m
        return None

    cache = {}
    n = 0
    for pid, m in metas.items():
        if "pair" not in m:
            continue
        ra, rb = find(m.get("run_a", "")), find(m.get("run_b", ""))
        if not ra or not rb or not ra.get("path") or not rb.get("path"):
            continue
        out = []
        for r in (ra, rb):
            p = r["path"]
            if p not in cache:
                try:
                    cache[p] = np.load(p, allow_pickle=True)["e_ref"]
                except Exception:
                    cache[p] = None
            out.append(cache[p])
        if out[0] is None or out[1] is None:
            continue
        arrs[pid + "|ref_cos"] = np.float32(cos_med(out[0], out[1]))
        n += 1
    # the embeddings were only needed for the cosine: drop them so the
    # summary stays small enough to copy
    arrs = {k: v for k, v in arrs.items() if not k.endswith("|e_fp")}
    np.savez_compressed(path, **arrs)
    print("wrote", path, "ref_cos pairs", n, "size",
          os.path.getsize(path) / 1e6, "MB")


if __name__ == "__main__":
    main(sys.argv[1])
