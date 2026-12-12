"""Reproduce the whole loop-fit analysis.

Run from the repository root:
    python analysis_loop_fit/run_all.py

The heavy step is select_fits.py (~10 min on 12 cores); everything else is fast.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

STEPS = [
    "extract_phase2_both.py",
    "select_fits.py",
    "add_growth_params.py",
    "update_fix20.py",
    "update_qwen359b.py",
    "add_ds15_L3000.py",
    "make_tables.py",
    "make_comparison_table.py",
    "make_figures.py",
    "make_summary_figures.py",
    "make_gain_figure.py",
    "make_pair_table.py",
    "make_pair_figure.py",
    "make_universal_figure.py",
]

for s in STEPS:
    p = os.path.join(HERE, s)
    print(f"\n=== {s}")
    subprocess.run([sys.executable, p], cwd=ROOT, check=True)
print("\nall done; results in", os.path.join(HERE, "out"))
