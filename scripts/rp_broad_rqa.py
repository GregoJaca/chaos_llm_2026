"""Compute RQA at RR=0.03 for every extracted trajectory on x11.

Writes /u0/grego/LLM/rp_paper_analysis/rqa_rr003.csv
Usage: python3 rp_broad_rqa.py [--workers 8]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = "/u0/grego/LLM/rp_extracted"
OUT = "/u0/grego/LLM/rp_paper_analysis/rqa_rr003.csv"
RR = 0.03


def one(path: str):
    sys.path.insert(0, "/tmp/rp_engine")
    from chaos_llm.rp.metrics import compute_rqa, pairwise_distance, threshold_matrix
    try:
        d = np.load(path, allow_pickle=True)
    except Exception:
        return []
    if "h_first" not in d.files or "h_last" not in d.files:
        return []
    meta = {}
    if "meta_json" in d.files:
        try:
            raw = d["meta_json"]
            meta = json.loads(str(raw.item())) if raw.shape == () else {}
        except Exception:
            meta = {}
    rel = os.path.relpath(path, ROOT).replace("\\", "/")
    parts = rel.split("/")
    model = str(meta.get("model") or (parts[1] if len(parts) > 1 else "?"))
    mode = str(meta.get("mode") or parts[0])
    prompt = str(meta.get("prompt") or meta.get("source") or "")
    temp = meta.get("T", "")
    rows = []
    for layer in ("first", "last"):
        X = d[f"h_{layer}"]
        if X.ndim == 3:
            X = X[0]
        if X.ndim != 2 or X.shape[0] < 100:
            continue
        X = X.astype(np.float32)
        D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
        R, info = threshold_matrix(D, target_rr=RR, method="quantile", theiler=1)
        m = compute_rqa(R, theiler=1, symmetric=True)
        rows.append(dict(
            relpath=rel, model=model, mode=mode, prompt=prompt, T=temp,
            N=int(X.shape[0]), layer=layer, eps=float(info["eps"]),
            rr=float(m["rr"]), det=float(m["det"]), lam=float(m["lam"]),
            tt=float(m["tt"]), l_mean=float(m["l_mean"]), l_max=float(m["l_max"]),
            entr=float(m["entr"]), n_diag=int(m["n_diag_lines"]),
        ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(ROOT, "**", "*.npz"), recursive=True))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, f): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            all_rows.extend(fut.result())
            if i % 50 == 0:
                print(f"{i}/{len(files)} files, {len(all_rows)} rows", flush=True)
    all_rows.sort(key=lambda r: (r["relpath"], r["layer"]))
    import csv
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("wrote", OUT, len(all_rows), "rows")


if __name__ == "__main__":
    main()
