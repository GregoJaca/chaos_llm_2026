"""Merge local D2 suite (spark_big_models, dim_acts, 3k softloop, synthetic) and x11 D2 suite into d2_final."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from d2_generate_all import curate_remarkable
from d2_methodology_and_pooling import study_cross_mode_synthesis


def _quantize_png(path: str) -> None:
    try:
        im = Image.open(path).convert("RGB")
        im_q = im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        tmp = path + ".qtmp.png"
        im_q.save(tmp, optimize=True)
        os.replace(tmp, path)
    except Exception:
        pass


def _copy_tree(src: str, dst: str) -> None:
    if not os.path.exists(src):
        return
    for dp, _, fns in os.walk(src):
        rel = os.path.relpath(dp, src)
        tdir = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(tdir, exist_ok=True)
        for fn in fns:
            shutil.copy2(os.path.join(dp, fn), os.path.join(tdir, fn))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-root", required=True)
    ap.add_argument("--x11-root", required=True)
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()

    if os.path.exists(args.out_root):
        shutil.rmtree(args.out_root)
    os.makedirs(args.out_root, exist_ok=True)

    for sub in ("00_methodology", "01_first_layer", "02_last_layer", "03_truncated_pre_loop", "04_creative_comparisons"):
        _copy_tree(os.path.join(args.local_root, sub), os.path.join(args.out_root, sub))
        _copy_tree(os.path.join(args.x11_root, sub), os.path.join(args.out_root, sub))

    # Merge catalogs
    recs: List[Dict[str, Any]] = []
    seen_pids = set()
    for root in (args.x11_root, args.local_root):
        cj = os.path.join(root, "06_data_for_pdf", "d2_catalog.json")
        if os.path.exists(cj):
            for r in json.load(open(cj, encoding="utf-8")).get("records", []):
                if r["plot_id"] not in seen_pids:
                    seen_pids.add(r["plot_id"])
                    recs.append(r)

    # Merge curve caches
    cache_bag: Dict[str, np.ndarray] = {}
    for root in (args.x11_root, args.local_root):
        cz = os.path.join(root, "06_data_for_pdf", "d2_curves_cache.npz")
        if os.path.exists(cz):
            with np.load(cz) as z:
                for k in z.files:
                    cache_bag[k] = z[k]

    curated = curate_remarkable(recs, args.out_root, target_max=72)
    data_dir = os.path.join(args.out_root, "06_data_for_pdf")
    os.makedirs(data_dir, exist_ok=True)
    if recs:
        keys = sorted({k for r in recs for k in r.keys()})
        with open(os.path.join(data_dir, "d2_catalog.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in recs:
                w.writerow({k: r.get(k, "") for k in keys})
    with open(os.path.join(data_dir, "d2_catalog.json"), "w", encoding="utf-8") as f:
        json.dump({"n_plots": len(recs), "n_curated": len(curated), "records": recs, "curated": curated}, f, indent=2)
    if cache_bag:
        np.savez_compressed(os.path.join(data_dir, "d2_curves_cache.npz"), **cache_bag)

    # Re-generate cross-mode synthesis figure on the full merged catalog!
    study_cross_mode_synthesis(args.out_root, os.path.join(args.out_root, "00_methodology"))

    # Copy methodology READMEs if present in local_root or x11_root
    for rname in ("README.md", os.path.join("00_methodology", "README.md")):
        for src_r in (args.x11_root, args.local_root):
            sp = os.path.join(src_r, rname)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(args.out_root, rname))
                break

    # Quantize all PNGs to 96-color palette (3x smaller, visually lossless)
    pngs = []
    for dp, _, fns in os.walk(args.out_root):
        for fn in fns:
            if fn.lower().endswith(".png"):
                pngs.append(os.path.join(dp, fn))
    with ProcessPoolExecutor(max_workers=16) as ex:
        list(ex.map(_quantize_png, pngs))

    tot_mb = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(args.out_root) for fn in fns) / (1024 * 1024)
    print(f"[d2_merge_suites] Merged {len(recs)} records, {len(curated)} curated, quantized {len(pngs)} PNGs -> {args.out_root} ({tot_mb:.2f} MB)")


if __name__ == "__main__":
    main()
