#!/usr/bin/env python3
"""Filter rendered phase-2 RPs by long-range recurrence and package PNGs only.

Reads LRR CSVs produced by lrr_scan.py, keeps PNGs with far_rr >= min_far_rr,
copies them into --dst (PNG files only, no raw data or auxiliary files), and
verifies every output PNG is valid and unique.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import os
import shutil

from PIL import Image

ROOT = os.path.expanduser("~/LLM")
DEFAULT_SRC = os.path.join(ROOT, "rp_phase2_all_2026-12-15", "figures")
DEFAULT_DST = os.path.join(ROOT, "rp_phase2_selected_2026-12-15")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lrr-csvs",
        nargs="+",
        default=[
            os.path.join(ROOT, "lrr_x11.csv"),
            os.path.join(ROOT, "lrr_spark.csv"),
        ],
    )
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--dst", default=DEFAULT_DST)
    ap.add_argument("--min-far-rr", type=float, default=0.040)
    args = ap.parse_args()

    rows = []
    for path in args.lrr_csvs:
        with open(path, encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))

    by_png = {r["png"]: r for r in rows}
    keep = sorted(
        (r for r in by_png.values() if float(r["far_rr"]) >= args.min_far_rr),
        key=lambda r: r["png"],
    )

    if os.path.exists(args.dst):
        shutil.rmtree(args.dst)
    os.makedirs(args.dst, exist_ok=True)

    hashes: set[str] = set()
    by_model = collections.Counter()
    by_mode = collections.Counter()
    for r in keep:
        name = r["png"]
        sp = os.path.join(args.src, name)
        dp = os.path.join(args.dst, name)
        if not os.path.isfile(sp):
            raise FileNotFoundError(f"Missing source PNG: {sp}")
        shutil.copy2(sp, dp)
        with Image.open(dp) as im:
            im.verify()
        with open(dp, "rb") as f:
            hashes.add(hashlib.md5(f.read()).hexdigest())
        by_model[r["model"]] += 1
        by_mode[r["mode"]] += 1

    out_files = os.listdir(args.dst)
    non_png = [f for f in out_files if not f.endswith(".png")]
    assert len(out_files) == len(keep), (len(out_files), len(keep))
    assert not non_png, non_png
    assert len(hashes) == len(keep), (len(hashes), len(keep))

    print(
        f"Packaged {len(out_files)} unique verified PNGs "
        f"(far_rr >= {args.min_far_rr:.3f}) in {args.dst}"
    )
    print("Models:", dict(sorted(by_model.items())))
    print("Modes:", dict(sorted(by_mode.items())))


if __name__ == "__main__":
    main()
