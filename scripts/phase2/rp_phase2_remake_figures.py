#!/usr/bin/env python3
"""Phase-2 'creative & remarkable' recurrence-plot remake.

Renders PNG-only figures in the style of rp_remake_2026-12-15:
  * single RPs (remarkable individual trajectories)
  * red/blue/black difference RPs (creative comparisons)
  * pre-loop truncated single RPs

Hidden states come from ~/LLM/rp_phase2_all_cache.  Run on the host that owns
the cache (x11 or spark); spark's early caches use a TT filename prefix.

    python3 rp_phase2_remake_make.py --host x11 --out ~/LLM/rp_phase2_remake_review
    ~/LLM/venv5/bin/python rp_phase2_remake_make.py --host spark --out ~/LLM/rp_phase2_remake_review
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = os.path.expanduser("~/LLM")
REPO = os.path.join(ROOT, "chaos_llm_2026")
CACHE = os.path.join(ROOT, "rp_phase2_all_cache")
sys.path.insert(0, os.path.join(REPO, "src"))
from chaos_llm.rp.metrics import (  # noqa: E402
    compute_rqa,
    detect_loop_onset,
    pairwise_distance,
    threshold_matrix,
)

RR = 0.05
THEILER = 1
MAX_RENDER_DIM = 1000

X11_MODELS = {"ds15", "mamba", "phi", "pythia", "qwen25", "qwen34", "qwen35", "randqwen"}
SPARK_MODELS = {"ds14", "phi4", "qwen314", "qwen35_9b"}
MODEL_NAMES = {
    "pythia": "Pythia-410M",
    "qwen25": "Qwen2.5-3B",
    "qwen34": "Qwen3-4B",
    "qwen35": "Qwen3.5-2B",
    "ds15": "DeepSeek-1.5B",
    "phi": "Phi-4-mini",
    "mamba": "Mamba-130M",
    "randqwen": "randQwen",
    "qwen314": "Qwen3-14B",
    "qwen35_9b": "Qwen3.5-9B",
    "ds14": "DeepSeek-14B",
    "phi4": "Phi-4",
}
MODE_LABEL = {
    "loop": "loop",
    "argmax": "greedy",
    "crn": "CRN",
    "sample_ind": "sampled",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#111111",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

COL_A = "#d62728"  # A only
COL_B = "#1f77b4"  # B only
COL_SHARED = "#111827"
DIFF4_CMAP = ListedColormap([COL_B, "#ffffff", COL_SHARED, COL_A])  # B, none, shared, A


def cache_path(run):
    model, p, temp, mode, steps = run
    base = f"{model}__{p}__T{temp}__{mode}__N{steps}"
    cands = [os.path.join(CACHE, base + ".npz"),
             os.path.join(CACHE, base.replace(f"__T{temp}__", f"__TT{temp}__") + ".npz")]
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(cands)


def load_layer(run, layer):
    with np.load(cache_path(run)) as z:
        ks = sorted(k for k in z.files if k.startswith("h_"))
        if layer == "first":
            k = ks[0]
        elif layer == "last":
            k = ks[-1]
        else:
            k = f"h_{int(layer):03d}"
        return z[k].astype(np.float32)


def make_rp(X):
    D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    R, info = threshold_matrix(D, target_rr=RR, method="quantile", theiler=THEILER)
    return D, R, info


def downsample_binary_or(R, max_dim=MAX_RENDER_DIM):
    n, m = R.shape
    if n <= max_dim and m <= max_dim:
        return np.asarray(R, dtype=bool)
    step = int(np.ceil(max(n, m) / max_dim))
    h, w = (n // step) * step, (m // step) * step
    blk = np.asarray(R, dtype=bool)[:h, :w].reshape(n // step, step, m // step, step)
    return np.any(blk, axis=(1, 3))


def diff_code(R_a, R_b):
    Ra = downsample_binary_or(R_a)
    Rb = downsample_binary_or(R_b)
    n = min(Ra.shape[0], Rb.shape[0])
    m = min(Ra.shape[1], Rb.shape[1])
    Ra, Rb = Ra[:n, :m], Rb[:n, :m]
    code = np.ones((n, m), dtype=np.uint8)
    code[Rb & ~Ra] = 0
    code[Ra & Rb] = 2
    code[Ra & ~Rb] = 3
    return code


def style_axes(ax, n, m, title):
    ax.set_xlim(0.5, m + 0.5)
    ax.set_ylim(0.5, n + 0.5)
    ax.set_xticks([1, n])
    ax.set_yticks([1, m])
    ax.set_xticklabels(["1", str(n)])
    ax.set_yticklabels(["1", str(m)])
    ax.tick_params(labelsize=10.3, width=0.6, length=3.0, pad=2.5)
    ax.set_xlabel(r"Step $j$", fontsize=11.5, labelpad=3)
    ax.set_ylabel(r"Step $i$", fontsize=11.5, labelpad=3)
    ax.set_title(title, fontsize=12.2, pad=7)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def new_fig():
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.135, top=0.905)
    return fig, ax


def draw_single(ax, R, title):
    n, m = R.shape
    ax.imshow(
        downsample_binary_or(R).astype(np.uint8),
        cmap="binary", vmin=0, vmax=1, origin="lower", aspect="equal",
        extent=(0.5, m + 0.5, 0.5, n + 0.5), interpolation="nearest", resample=False,
    )
    style_axes(ax, n, m, title)


def draw_diff(ax, R_a, R_b, title, label_a, label_b):
    n = min(R_a.shape[0], R_b.shape[0])
    m = min(R_a.shape[1], R_b.shape[1])
    code = diff_code(R_a, R_b)
    ax.imshow(
        code, cmap=DIFF4_CMAP, vmin=0, vmax=3, origin="lower", aspect="equal",
        extent=(0.5, m + 0.5, 0.5, n + 0.5), interpolation="nearest", resample=False,
    )
    style_axes(ax, n, m, title)
    handles = [
        Patch(facecolor=COL_A, edgecolor="none", label=label_a),
        Patch(facecolor=COL_B, edgecolor="none", label=label_b),
        Patch(facecolor=COL_SHARED, edgecolor="none", label="Shared"),
    ]
    leg = ax.legend(
        handles=handles, loc="upper left", fontsize=7.2, frameon=True,
        facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.25,
        handlelength=1.1, handleheight=1.0, handletextpad=0.5, labelspacing=0.22,
        borderaxespad=0.15,
    )
    leg.set_zorder(5)


# --------------------------------------------------------------------------- #
# Specs
# --------------------------------------------------------------------------- #
SPECS = []


def run_id(s):
    model, p, temp, mode = s.split("__")
    return (model, p, temp.lstrip("T"), mode, 1600)


def slug(s):
    return s.replace(".", "p").replace("__", "_")


def add_single(key, s, layer, title=None, note=""):
    run = run_id(s)
    title = title or f"{MODEL_NAMES[run[0]]} | {MODE_LABEL[run[3]]}"
    SPECS.append(dict(kind="single", key=key, run=run, layer=layer, title=title, note=note))


def add_diff(key, s_a, layer_a, s_b, layer_b, label_a, label_b, title, note=""):
    ra, rb = run_id(s_a), run_id(s_b)
    SPECS.append(dict(kind="diff", key=key, run_a=ra, layer_a=layer_a, run_b=rb, layer_b=layer_b,
                      label_a=label_a, label_b=label_b, title=title, note=note))


def add_preloop(key, s, layer, note=""):
    run = run_id(s)
    SPECS.append(dict(kind="preloop", key=key, run=run, layer=layer,
                      title=f"{MODEL_NAMES[run[0]]} | {MODE_LABEL[run[3]]} (pre-loop)", note=note))


# ---- Remarkable singles (phase-2 new data) --------------------------------- #
# Previous curated 8 (new style, all 4-layer cache)
add_single("s01", "pythia__p2__T1.0__loop", "last", note="fan opening from drifting diagonal band")
add_single("s02", "pythia__p1__T2.0__loop", "first", note="staircase into frozen block")
add_single("s03", "qwen25__p2__T1.0__loop", "first", note="regime block after curved transient")
add_single("s04", "qwen34__p1__T2.0__loop", "first", note="nested recurrent blocks")
add_single("s05", "qwen314__p2__T1.0__loop", "first", note="jagged chain of recurring clusters")
add_single("s06", "ds15__p1__T2.0__loop", "first", note="long-period recurrence bands")
add_single("s07", "pythia__p3__T1.0__loop", "last", note="layered staircase")
add_single("s08", "phi__p3__T1.0__loop", "first", note="shattered blocks")
# New candidates from qa3/qa4/qa5
add_single("s09", "phi4__p4__T1.0__loop", 30, note="solid fan wedge")
add_single("s10", "qwen25__p3__T0__argmax", 35, note="blocky greedy grid")
add_single("s11", "qwen314__p1__T0.35__loop", 39, note="full-plot crosshatch lattice")
add_single("s12", "qwen314__p7__T1.0__loop", 30, note="dense wedge and diagonal")
add_single("s13", "qwen35_9b__p4__T0__argmax", 8, note="greedy lattice")
add_single("s14", "qwen35_9b__p4__T1.0__loop", 8, note="gray fan")
add_single("s15", "qwen35_9b__p5__T0__argmax", 31, note="greedy lattice with diagonal")
add_single("s16", "qwen35_9b__p7__T0__argmax", 24, note="greedy lattice with diagonal")
add_single("s17", "qwen35__p1__T1.0__loop", 23, note="upper-right checker block")
add_single("s18", "mamba__p1__T1.0__crn", 6, note="CRN fine texture")
add_single("s19", "mamba__p4__T0__argmax", 18, note="regular greedy lattice")
add_single("s20", "phi__p2__T0__argmax", 24, note="blocky greedy grid")
add_single("s21", "qwen314__p4__T0__argmax", 10, note="fine greedy lattice")
add_single("s22", "ds14__p1__T1.0__crn", 36, note="rich CRN lattice")
add_single("s23", "ds14__p1__T1.0__loop", 12, note="3000-step long loop",)
add_single("s24", "phi4__p1__T0.5__loop", 10, note="lattice with blocks")
add_single("s25", "phi4__p1__T1.0__sample_ind", 30, note="sampled-feedback lattice")
add_single("s26", "phi__p3__T1.0__loop", 8, note="shattered-block variant")
# fix s23 steps = 3000 via explicit override after creation
for sp in SPECS:
    if sp["key"] == "s23":
        sp["run"] = ("ds14", "p1", "1.0", "loop", 3000)

# ---- Creative comparisons: first vs last layer ----------------------------- #
fl = [
    ("c01", "qwen34__p2__T1.0__loop", "Last layer only", "First layer only",
     "Qwen3-4B | loop"),
    ("c02", "qwen35_9b__p3__T1.0__loop", "Last layer only", "First layer only",
     "Qwen3.5-9B | loop"),
    ("c03", "qwen314__p2__T1.0__loop", "Last layer only", "First layer only",
     "Qwen3-14B | loop"),
    ("c04", "ds14__p7__T1.0__loop", "Last layer only", "First layer only",
     "DeepSeek-14B | loop"),
    ("c05", "qwen34__p2__T0__argmax", "Last layer only", "First layer only",
     "Qwen3-4B | greedy"),
    ("c06", "ds15__p1__T0.35__loop", "Last layer only", "First layer only",
     "DeepSeek-1.5B | loop T=0.35"),
    ("c07", "pythia__p1__T1.0__crn", "Last layer only", "First layer only",
     "Pythia-410M | CRN"),
    ("c08", "qwen25__p4__T0__argmax", "Last layer only", "First layer only",
     "Qwen2.5-3B | greedy"),
    ("c09", "phi__p2__T0__argmax", "Last layer only", "First layer only",
     "Phi-4-mini | greedy"),
    ("c10", "qwen35_9b__p4__T1.0__loop", "Last layer only", "First layer only",
     "Qwen3.5-9B | loop"),
    ("c11", "ds14__p3__T1.0__loop", "Last layer only", "First layer only",
     "DeepSeek-14B | loop"),
    ("c12", "qwen314__p5__T1.0__loop", "Last layer only", "First layer only",
     "Qwen3-14B | loop"),
    ("c13", "ds15__p1__T1.0__loop", "Last layer only", "First layer only",
     "DeepSeek-1.5B | loop"),
    ("c14", "pythia__p2__T1.0__loop", "Last layer only", "First layer only",
     "Pythia-410M | loop"),
]
for key, s, lab_a, lab_b, title in fl:
    add_diff(key, s, "last", s, "first", lab_a, lab_b, title, "first vs last layer")

# ---- Creative comparisons: temperature (p1 loop, T=0.35 vs T=2.0) --------- #
temps = [
    ("c15", "pythia", 12, "Pythia-410M"),
    ("c16", "ds14", 12, "DeepSeek-14B"),
    ("c17", "qwen25", 9, "Qwen2.5-3B"),
    ("c18", "qwen34", 9, "Qwen3-4B"),
    ("c19", "ds15", 7, "DeepSeek-1.5B"),
    ("c20", "qwen314", 10, "Qwen3-14B"),
]
for key, m, layer, name in temps:
    add_diff(key, f"{m}__p1__T0.35__loop", layer, f"{m}__p1__T2.0__loop", layer,
             "T = 0.35 only", "T = 2.0 only", f"{name} | loop · T 0.35 vs 2.0", "temperature contrast")

# ---- Creative comparisons: modes / CRN vs IND ------------------------------ #
add_diff("c21", "qwen25__p2__T1.0__loop", "last", "qwen25__p2__T0__argmax", "last",
         "loop only", "greedy only", "Qwen2.5-3B | loop vs greedy", "feedback mode contrast")
add_diff("c22", "pythia__p2__T1.0__loop", "last", "pythia__p2__T0__argmax", "first",
         "loop only", "greedy only", "Pythia-410M | loop vs greedy", "feedback mode contrast")
add_diff("c23", "qwen314__p7__T1.0__loop", 20, "qwen314__p7__T0__argmax", 10,
         "loop only", "greedy only", "Qwen3-14B | loop vs greedy", "feedback mode contrast")
add_diff("c24", "qwen35_9b__p3__T1.0__loop", 16, "qwen35_9b__p3__T0__argmax", 8,
         "loop only", "greedy only", "Qwen3.5-9B | loop vs greedy", "feedback mode contrast")
add_diff("c25", "ds15__p1__T1.0__crn", "first", "ds15__p1__T1.0__sample_ind", "first",
         "CRN only", "sampled only", "DeepSeek-1.5B | CRN vs sampled", "sampling mode contrast")
add_diff("c26", "qwen314__p1__T1.0__crn", 10, "qwen314__p1__T1.0__sample_ind", 10,
         "CRN only", "sampled only", "Qwen3-14B | CRN vs sampled", "sampling mode contrast")
add_diff("c27", "pythia__p1__T1.0__crn", 6, "pythia__p1__T1.0__loop", 12,
         "CRN only", "loop only", "Pythia-410M | CRN vs loop", "sampling vs loop contrast")

# ---- Creative comparisons: models ------------------------------------------ #
add_diff("c28", "mamba__p2__T1.0__loop", "last", "pythia__p2__T1.0__loop", "last",
         "Mamba-130M only", "Pythia-410M only", "Mamba-130M vs Pythia-410M | loop", "model contrast")
add_diff("c29", "qwen34__p2__T1.0__loop", 9, "qwen25__p2__T1.0__loop", 27,
         "Qwen3-4B only", "Qwen2.5-3B only", "Qwen3-4B vs Qwen2.5-3B | loop", "model contrast")
add_diff("c30", "pythia__p2__T1.0__loop", 12, "qwen35__p2__T1.0__loop", 6,
         "Pythia-410M only", "Qwen3.5-2B only", "Pythia-410M vs Qwen3.5-2B | loop", "model contrast")
add_diff("c31", "ds14__p2__T1.0__loop", 12, "qwen314__p2__T1.0__loop", 10,
         "DeepSeek-14B only", "Qwen3-14B only", "DeepSeek-14B vs Qwen3-14B | loop", "model contrast")

# ---- Pre-loop truncations --------------------------------------------------- #
pre = [
    ("p01", "qwen35_9b__p4__T1.0__loop", 8),
    ("p02", "qwen35_9b__p7__T1.0__loop", 8),
    ("p03", "qwen35_9b__p6__T1.0__loop", 8),
    ("p04", "qwen35_9b__p1__T2.0__loop", 8),
    ("p05", "qwen314__p1__T2.0__loop", 10),
    ("p06", "qwen35_9b__p3__T1.0__loop", 31),
    ("p07", "phi__p1__T0.35__loop", 8),
    ("p08", "qwen25__p1__T0.35__loop", 9),
]
for key, s, layer in pre:
    add_preloop(key, s, layer, "trajectory truncated at detected loop onset")

# Final curated selection: key -> output stem (PNG only, numbered by category)
SELECTED = {
    # remarkable singles (24)
    "s01": "01_single_pythia_p2_T1.0_loop_L23",
    "s02": "02_single_pythia_p1_T2.0_loop_L06",
    "s03": "03_single_qwen25_p2_T1.0_loop_L09",
    "s04": "04_single_qwen34_p1_T2.0_loop_L09",
    "s05": "05_single_qwen314_p2_T1.0_loop_L10",
    "s06": "06_single_ds15_p1_T2.0_loop_L07",
    "s07": "07_single_pythia_p3_T1.0_loop_L23",
    "s08": "08_single_phi_p3_T1.0_loop_L08",
    "s09": "09_single_phi4_p4_T1.0_loop_L30",
    "s10": "10_single_qwen25_p3_T0_greedy_L35",
    "s11": "11_single_qwen314_p1_T0.35_loop_L39",
    "s12": "12_single_qwen314_p7_T1.0_loop_L30",
    "s13": "13_single_qwen35_9b_p4_T0_greedy_L08",
    "s14": "14_single_qwen35_9b_p4_T1.0_loop_L08",
    "s15": "15_single_qwen35_9b_p5_T0_greedy_L31",
    "s17": "16_single_qwen35_p1_T1.0_loop_L23",
    "s18": "17_single_mamba_p1_T1.0_crn_L06",
    "s19": "18_single_mamba_p4_T0_greedy_L18",
    "s20": "19_single_phi_p2_T0_greedy_L24",
    "s21": "20_single_qwen314_p4_T0_greedy_L10",
    "s22": "21_single_ds14_p1_T1.0_crn_L36",
    "s23": "22_single_ds14_p1_T1.0_loop_N3000_L12",
    "s24": "23_single_phi4_p1_T0.5_loop_L10",
    "s25": "24_single_phi4_p1_T1.0_sampled_L30",
    # pre-loop truncated singles (7)
    "p07": "25_preloop_phi_p1_T0.35_loop_L08",
    "p08": "26_preloop_qwen25_p1_T0.35_loop_L09",
    "p01": "27_preloop_qwen35_9b_p4_T1.0_loop_L08",
    "p02": "28_preloop_qwen35_9b_p7_T1.0_loop_L08",
    "p03": "29_preloop_qwen35_9b_p6_T1.0_loop_L08",
    "p04": "30_preloop_qwen35_9b_p1_T2.0_loop_L08",
    "p05": "31_preloop_qwen314_p1_T2.0_loop_L10",
    # creative comparisons (18)
    "c06": "32_compare_ds15_p1_T0.35_loop_first_vs_last",
    "c07": "33_compare_pythia_p1_T1.0_crn_first_vs_last",
    "c09": "34_compare_phi_p2_T0_greedy_first_vs_last",
    "c11": "35_compare_ds14_p3_T1.0_loop_first_vs_last",
    "c14": "36_compare_pythia_p2_T1.0_loop_first_vs_last",
    "c03": "37_compare_qwen314_p2_T1.0_loop_first_vs_last",
    "c10": "38_compare_qwen35_9b_p4_T1.0_loop_first_vs_last",
    "c15": "39_compare_pythia_p1_loop_T0.35_vs_T2.0_L12",
    "c17": "40_compare_qwen25_p1_loop_T0.35_vs_T2.0_L09",
    "c18": "41_compare_qwen34_p1_loop_T0.35_vs_T2.0_L09",
    "c16": "42_compare_ds14_p1_loop_T0.35_vs_T2.0_L12",
    "c21": "43_compare_qwen25_p2_loop_vs_greedy",
    "c22": "44_compare_pythia_p2_loop_vs_greedy",
    "c23": "45_compare_qwen314_p7_loop_vs_greedy",
    "c24": "46_compare_qwen35_9b_p3_loop_vs_greedy",
    "c28": "47_compare_mamba_vs_pythia_p2_loop",
    "c29": "48_compare_qwen34_vs_qwen25_p2_loop",
    "c30": "49_compare_pythia_vs_qwen35_p2_loop",
}


def host_of_run(run):
    return "x11" if run[0] in X11_MODELS else "spark"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for sp in SPECS:
        if args.final and sp["key"] not in SELECTED:
            continue
        if args.only and sp["key"] not in args.only:
            continue
        if sp["kind"] == "single":
            if host_of_run(sp["run"]) != args.host:
                continue
            D, R, info = make_rp(load_layer(sp["run"], sp["layer"]))
            fig, ax = new_fig()
            draw_single(ax, R, sp["title"])
            n = R.shape[0]
            stem = f"{sp['key']}_single_{slug(sp['run'][0])}_{sp['run'][1]}_{sp['run'][2]}_{sp['run'][3]}_L{sp['layer']}"
        elif sp["kind"] == "diff":
            if host_of_run(sp["run_a"]) != args.host:
                continue
            Da, Ra, ia = make_rp(load_layer(sp["run_a"], sp["layer_a"]))
            Db, Rb, ib = make_rp(load_layer(sp["run_b"], sp["layer_b"]))
            fig, ax = new_fig()
            draw_diff(ax, Ra, Rb, sp["title"], sp["label_a"], sp["label_b"])
            n = Ra.shape[0]
            stem = f"{sp['key']}_diff_{slug(sp['run_a'][0])}_{sp['run_a'][1]}_{sp['run_a'][2]}_{sp['run_a'][3]}_vs_{slug(sp['run_b'][0])}_{sp['run_b'][1]}_{sp['run_b'][2]}_{sp['run_b'][3]}"
        else:
            if host_of_run(sp["run"]) != args.host:
                continue
            X = load_layer(sp["run"], sp["layer"])
            D_full = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
            li = detect_loop_onset(D=D_full)
            onset = int(li["onset_idx"])
            D_cut = D_full[:onset, :onset]
            R, info = threshold_matrix(D_cut, target_rr=RR, method="quantile", theiler=THEILER)
            fig, ax = new_fig()
            draw_single(ax, R, sp["title"])
            n = onset
            stem = f"{sp['key']}_preloop_{slug(sp['run'][0])}_{sp['run'][1]}_{sp['run'][2]}_{sp['run'][3]}_L{sp['layer']}_N{onset}"
            print(f"  preloop {sp['key']} {sp['run']} L{sp['layer']}: onset={onset} period={li.get('period')}", flush=True)
        if args.final:
            base = SELECTED[sp["key"]]
            if sp["kind"] == "preloop":
                base = f"{base}_N{n}"
            out = os.path.join(args.out, base + ".png")
        else:
            out = os.path.join(args.out, stem + ".png")
        fig.savefig(out, format="png", bbox_inches="tight", pad_inches=0.03, dpi=300)
        plt.close(fig)
        print(f"wrote {os.path.basename(out)} (N={n})", flush=True)


if __name__ == "__main__":
    main()
