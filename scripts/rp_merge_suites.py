"""Merge local/Spark rp_suite with x11-rendered rp_suite_x11 into unified results/rp_suite."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
for p in (SRC_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from rp_generate_all import curate_remarkable  # noqa: E402


def merge_suites(local_suite: str, x11_suite: str) -> None:
    cat_loc_p = os.path.join(local_suite, "06_data_for_pdf", "rp_catalog.json")
    cat_x11_p = os.path.join(x11_suite, "06_data_for_pdf", "rp_catalog.json")
    if not os.path.exists(cat_loc_p) or not os.path.exists(cat_x11_p):
        raise FileNotFoundError(f"Expected both catalogs: {cat_loc_p} and {cat_x11_p}")

    cat_loc = json.load(open(cat_loc_p, encoding="utf-8"))
    cat_x11 = json.load(open(cat_x11_p, encoding="utf-8"))

    # Copy PNGs from x11_suite into local_suite preserving relative directory layout
    copied = 0
    for root, _, files in os.walk(x11_suite):
        rel_dir = os.path.relpath(root, x11_suite)
        if rel_dir.startswith(("05_remarkable_curated", "06_data_for_pdf", "00_methodology")):
            continue
        for fn in files:
            if not fn.endswith(".png"):
                continue
            dst_dir = os.path.join(local_suite, rel_dir)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(os.path.join(root, fn), os.path.join(dst_dir, fn))
            copied += 1

    # Copy x11 packed cache alongside local cache cleanly
    x11_cache = os.path.join(x11_suite, "06_data_for_pdf", "rp_packed_cache.npz")
    if os.path.exists(x11_cache):
        shutil.copy2(x11_cache, os.path.join(local_suite, "06_data_for_pdf", "rp_packed_cache_x11.npz"))

    # Deduplicate catalog records by png_relpath (prefer x11 version if collision, though subdirs are distinct)
    merged_map: Dict[str, Dict[str, Any]] = {}
    for rec in cat_loc["records"]:
        merged_map[rec["png_relpath"]] = rec
    for rec in cat_x11["records"]:
        merged_map[rec["png_relpath"]] = rec

    all_records = sorted(merged_map.values(), key=lambda r: r["png_relpath"])
    pack_shapes: Dict[str, Any] = {}
    pack_shapes.update(cat_loc.get("pack_shapes", {}))
    pack_shapes.update(cat_x11.get("pack_shapes", {}))

    curated = curate_remarkable(all_records, suite_root=local_suite, target_max=84)

    data_dir = os.path.join(local_suite, "06_data_for_pdf")
    all_keys = sorted({k for r in all_records for k in r.keys()})
    with open(os.path.join(data_dir, "rp_catalog.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in all_records:
            w.writerow({k: r.get(k, "") for k in all_keys})
    with open(os.path.join(data_dir, "rp_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_plots": len(all_records),
                "n_curated": len(curated),
                "pack_shapes": pack_shapes,
                "records": all_records,
                "curated": curated,
            },
            f,
            indent=2,
        )

    total_pngs = sum(1 for r, _, fs in os.walk(local_suite) for fn in fs if fn.endswith(".png") and "05_remarkable_curated" not in r and "00_methodology" not in r)
    print(f"[rp_merge_suites] Copied {copied} x11 PNGs. Unified catalog: {len(all_records)} records, {total_pngs} unique suite PNGs, {len(curated)} curated copies.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-suite", default=os.path.join(REPO_ROOT, "results", "rp_suite"))
    ap.add_argument("--x11-suite", default=os.path.join(REPO_ROOT, "results", "rp_suite_x11"))
    args = ap.parse_args()
    merge_suites(args.local_suite, args.x11_suite)


if __name__ == "__main__":
    main()
