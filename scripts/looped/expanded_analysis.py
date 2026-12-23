"""Analysis and figure suite for the expanded looped-LM campaign.

Focuses on non-saturated regimes: horizon-resolved divergence, latency to a
sustained 25-in-50 window, radius x R phase maps, and matched Inkling runs.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from chaos_llm.rp.metrics import compute_rqa, detect_loop_onset, pairwise_distance, threshold_matrix  # noqa: E402

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32", "sensenova_fp32",
        "inkling_fp32", "inkling_base_fp32"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125",
    "sensenova_fp32": "SenseNova-Loop-9B", "inkling_fp32": "Inkling-2-Mini",
    "inkling_base_fp32": "Inkling-2-Mini-Base",
}
MATCH_TAGS = ["inkling_bf16", "inkling_base_bf16"]
MATCH_PRETTY = {"inkling_bf16": "Inkling trained", "inkling_base_bf16": "Inkling Base"}
COLORS = {"ar": "#1f77b4", "loop": "#2ca02c"}
HORIZONS = [50, 100, 200, 400, 800]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def med(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def quant(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if a.size else float("nan")


def window_end(flips, win=50, need=25):
    """First step at which a trailing window contains >= need flips."""
    fl = np.asarray(flips, bool)
    K, T = fl.shape
    out = np.full(K, -1, dtype=int)
    if T < win:
        return out
    c = np.concatenate([np.zeros((K, 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
    counts = c[:, win:] - c[:, :-win]
    hit = counts >= need
    for k in range(K):
        idx = np.flatnonzero(hit[k])
        if idx.size:
            out[k] = int(idx[0] + win - 1)
    return out


def prefix_stats(flips, H):
    fl = np.asarray(flips, bool)[:, :H]
    K, T = fl.shape
    anyf = fl.any(axis=1)
    first = np.where(anyf, fl.argmax(axis=1), -1)
    if T < 50:
        winf = fl.sum(axis=1) >= max(1, int(0.5 * T))
    else:
        c = np.concatenate([np.zeros((K, 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
        counts = c[:, 50:] - c[:, :-50]
        winf = (counts >= 25).any(axis=1)
    return float(anyf.mean()), float(winf.mean()), first


def pass_growth(dp):
    if dp is None or dp.size == 0:
        return float("nan"), float("nan")
    dp = np.asarray(dp, float)
    if dp.ndim != 3 or dp.shape[1] < 2:
        return float("nan"), float("nan")
    vals0, vals1 = [], []
    for p in range(dp.shape[1] - 1):
        for t, store in ((0, vals0), (-1, vals1)):
            a, b = dp[:, p + 1, t], dp[:, p, t]
            ok = np.isfinite(a) & np.isfinite(b) & (b > 1e-12)
            if ok.any():
                store.append(med(a[ok] / b[ok]))
    g0 = float(np.exp(np.mean(np.log(vals0)))) if vals0 else float("nan")
    g1 = float(np.exp(np.mean(np.log(vals1)))) if vals1 else float("nan")
    return g0, g1


def analyze(path, phase, tag, mode, r, R, pi):
    meta = json.load(open(os.path.join(os.path.dirname(path), "meta.json")))
    z = np.load(path, allow_pickle=True)
    fl = z["flips"]
    K, T = fl.shape
    anyf, winf, first = prefix_stats(fl, T)
    wend = window_end(fl)
    row = dict(phase=phase, tag=tag, mode=mode, r=float(r), R=int(R), prompt_idx=int(pi),
               T=T, K=K, dtype=meta.get("dtype", ""), temp=float(meta.get("temp", 1.0)),
               loop_alpha=float(meta.get("loop_alpha", 1.0)), seed=int(meta.get("seed", 0)), any_frac=anyf, win_frac=winf,
               r_eff=float(np.median(z["r_eff"])) if "r_eff" in z.files else float(r),
               med_first=med(first[first >= 0]), med_window_end=med(wend[wend >= 0]),
               first_q25=quant(first[first >= 0], .25), first_q75=quant(first[first >= 0], .75),
               window_q25=quant(wend[wend >= 0], .25), window_q75=quant(wend[wend >= 0], .75),
               flip_rate=float(fl.mean()))
    for H in HORIZONS:
        a, w, _ = prefix_stats(fl, H)
        row[f"any_T{H}"] = a
        row[f"win_T{H}"] = w
    dh = z["dh_read"].astype(float)
    dm = np.median(dh, axis=0)
    for t in [0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 800, T - 1]:
        row[f"dh_{t}"] = med(dh[:, min(t, T - 1)])
    row["amp"] = row[f"dh_{T-1}"] / row["dh_0"] if row["dh_0"] > 1e-30 else float("nan")
    if "m_ref" in z.files:
        mnorm = z["m_ref"].astype(float) / max(float(meta.get("temp", 1.0)), 1e-12)
        row["margin_low_frac"] = float(np.mean(mnorm < 1))
        row["margin_med_norm"] = med(mnorm)
    else:
        row["margin_low_frac"] = row["margin_med_norm"] = float("nan")
    row["response_sig"] = hashlib.sha1(dh.tobytes() + fl.tobytes()).hexdigest()[:12]
    row["floor_flag"] = int((row["dh_0"] <= 1e-30 or row["r_eff"] <= 1e-14) and winf > 0)
    for factor in (2, 10, 100):
        hit = np.flatnonzero(dm >= factor * max(dm[0], 1e-30))
        row[f"t_dh{factor}"] = int(hit[0] + 1) if hit.size and dm[0] > 1e-30 else (T if dm[0] > 1e-30 else float("nan"))
    tr = z["top1_ref"]
    row["uniq_top1"] = int(np.unique(tr).size)
    if "exit_exp_rows" in z.files and z["exit_exp_rows"].size:
        ex = z["exit_exp_rows"].astype(float)
        row["exit_exp_ref"] = med(ex[0])
        row["exit_exp_rows"] = med(ex[1:])
        row["exit_shift"] = med(np.abs(ex[1:] - ex[:1]))
    else:
        row["exit_exp_ref"] = row["exit_exp_rows"] = row["exit_shift"] = float("nan")
    li = detect_loop_onset(token_ids=tr)
    row["loop_detected"] = int(bool(li.get("has_loop")))
    row["loop_period"] = li.get("period") or ""
    dp = z["dh_pass"] if "dh_pass" in z.files else None
    row["pass_growth_t0"], row["pass_growth_tend"] = pass_growth(dp)
    if "h_ref_pass" in z.files and z["h_ref_pass"].size:
        hp = z["h_ref_pass"].astype(np.float32)
        nrm = np.linalg.norm(hp, axis=-1)
        a, b = hp[0], hp[-1]
        row["href_cos_firstlast"] = med(np.sum(a * b, -1) / np.maximum(nrm[0] * nrm[-1], 1e-9))
    else:
        row["href_cos_firstlast"] = float("nan")
    if "h_ref_read" in z.files and z["h_ref_read"].size:
        hr = z["h_ref_read"].astype(np.float32)
        D = pairwise_distance(hr, metric="cosine")
        Rp, _ = threshold_matrix(D, target_rr=.03, method="quantile", theiler=1)
        q = compute_rqa(Rp, theiler=1)
        row["rqa_det"], row["rqa_lam"] = q["det"], q["lam"]
        row["rqa_entr"] = q["entr_norm"]
        row["rqa_lmean"] = q["l_mean"]
        row["rqa_tt"] = q["tt"]
        row["rqa_rr"] = q["rr"]
    else:
        row["rqa_det"] = row["rqa_lam"] = row["rqa_entr"] = float("nan")
        row["rqa_lmean"] = row["rqa_tt"] = row["rqa_rr"] = float("nan")
    row["path"] = str(path)
    return row


def discover(root):
    runs = []
    patterns = [
        ("fine", "*/p0/fine_r/r*/*/softloop.npz"),
        ("ultrafine", "*/p0/ultrafine_r/r*/*/softloop.npz"),
        ("match", "*/p0/match/r*/R*/p*/*/softloop.npz"),
        ("rR", "*/p0/rR/r*/R*/*/softloop.npz"),
        ("mp", "*/p0/mp/r*/p*/*/softloop.npz"),
        ("mp_radius", "*/p0/mp_radius/r*/p*/*/softloop.npz"),
        ("temp", "*/p0/temp_sweep/T*/r*/loop/softloop.npz"),
        ("temp_confirm", "*/p0/temp_confirm/T*/r*/loop/softloop.npz"),
        ("temp_mp", "*/p0/temp_mp/T*/r*/p*/*/softloop.npz"),
        ("temp_mp2", "*/p0/temp_mp2/T*/r*/p*/*/softloop.npz"),
        ("temp_seed", "*/p0/temp_seed/T*/r*/p*/s*/*/softloop.npz"),
        ("rand_init", "*/p0/rand_init/T*/r*/p*/*/softloop.npz"),
        ("rand_init_seed", "*/p0/rand_init_seed/T*/r*/p*/s*/*/softloop.npz"),
        ("seed_rep", "*/p0/seed_rep/r*/s*/*/softloop.npz"),
        ("rR_extra", "*/p0/rR_extra/R*/r*/*/softloop.npz"),
        ("rR_extra2", "*/p0/rR_extra2/R*/r*/*/softloop.npz"),
        ("temp_R2", "*/p0/temp_R2/T*/r*/*/softloop.npz"),
        ("temp_R2_mp", "*/p0/temp_R2_mp/T*/r*/p*/*/softloop.npz"),
    ]
    for phase, pat in patterns:
        for path in sorted(glob.glob(os.path.join(root, pat))):
            rel = os.path.relpath(path, root).replace("\\", "/")
            parts = rel.split("/")
            tag = parts[0]
            mode = parts[-2]
            if phase in ("fine", "ultrafine"):
                r = float(parts[3][1:]); R = None; pi = 0
            elif phase == "match":
                r = float(parts[3][1:]); R = int(parts[4][1:]); pi = int(parts[5][1:])
            elif phase == "rR":
                r = float(parts[3][1:]); R = int(parts[4][1:]); pi = 0
            elif phase in ("mp", "mp_radius"):
                r = float(parts[3][1:]); R = None; pi = int(parts[4][1:])
            elif phase in ("temp", "temp_R2", "temp_confirm"):
                r = float(parts[4][1:]); R = None; pi = 0
            elif phase == "temp_R2_mp":
                r = float(parts[4][1:]); R = None; pi = int(parts[5][1:])
            elif phase in ("temp_mp", "temp_mp2", "rand_init", "rand_init_seed"):
                r = float(parts[4][1:]); R = None; pi = int(parts[5][1:])
            elif phase == "temp_seed":
                r = float(parts[4][1:]); R = None; pi = int(parts[5][1:])
            elif phase == "seed_rep":
                r = float(parts[3][1:]); R = None; pi = 0
            else:
                r = float(parts[4][1:]); R = int(parts[3][1:]); pi = 0
            meta = json.load(open(os.path.join(os.path.dirname(path), "meta.json")))
            if R is None:
                R = int(meta.get("R", 0))
            runs.append(dict(path=path, phase=phase, tag=tag, mode=mode, r=r, R=R, pi=pi))
    return runs


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 160, "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8,
        "axes.grid": True, "grid.alpha": .22, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def save(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fine_figures(rows, root, figdir, plt):
    fine = [r for r in rows if r["phase"] in ("fine", "ultrafine")]
    if not fine:
        return
    def run_path(tag, r, mode):
        for sub in ("fine_r", "ultrafine_r"):
            p = os.path.join(root, tag, "p0", sub, f"r{r:g}", mode, "softloop.npz")
            if os.path.exists(p):
                return p
        return os.path.join(root, tag, "p0", "fine_r", f"r{r:g}", mode, "softloop.npz")
    def pick_radius(rr, tag):
        clean = [r for r in rr if not int(r.get("floor_flag", 0) or 0)]
        unique = [r for r in clean if sum(1 for x in fine if x["tag"] == tag and x["mode"] == "loop" and x["response_sig"] == r["response_sig"]) == 1]
        return min(unique or clean or rr, key=lambda r: abs(r["win_T800"] - .5))
    # Initial response plateaus reveal radii that are not independently resolved.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        sub = [r for r in fine if r["tag"] == tag and r["r"] > 0]
        if not sub:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        for mode in ("ar", "loop"):
            ss = [r for r in sub if r["mode"] == mode]
            radii = sorted(set(r["r"] for r in ss))
            vals = [med([r["dh_0"] for r in ss if r["r"] == x]) for x in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.3, color=COLORS[mode], label=mode.upper())
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-8)
        ax.set_xlabel("requested radius r"); ax.set_ylabel("median dh(0)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Initial hidden-state response — plateaus indicate unresolved radii", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_dh0_plateaus.png"))

    # Requested versus effective radius after embedding-dtype cast.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        sub = [r for r in fine if r["tag"] == tag and r["r"] > 0]
        if not sub:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        for mode in ("ar", "loop"):
            ss = [r for r in sub if r["mode"] == mode]
            ax.scatter([r["r"] for r in ss], [r["r_eff"] for r in ss], s=22, alpha=.75,
                       color=COLORS[mode], label=mode.upper())
        lim = [min(min(r["r_eff"] for r in sub), 1e-12), max(max(r["r_eff"] for r in sub), 1e-8)]
        ax.plot(lim, lim, "k--", lw=.8, alpha=.5)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-12)
        ax.set_xlabel("requested radius r"); ax.set_ylabel("effective radius after cast")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Requested versus effective prompt-embedding perturbation", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_effective_radius.png"))

    # Zero-radius floor, kept separate from the log-radius transitions.
    zero = [r for r in fine if r["r"] == 0]
    if zero:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        x = np.arange(len(TAGS))
        for ax, quantity, ylabel in ((axes[0], "win_T800", "window-diverged fraction at r=0"),
                                      (axes[1], "dh_0", "median dh(0) at r=0")):
            vals = [med([r[quantity] for r in zero if r["tag"] == t]) for t in TAGS]
            ax.bar(x, vals, color=["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#8c564b"])
            ax.set_xticks(x); ax.set_xticklabels([PRETTY[t] for t in TAGS], rotation=25, ha="right")
            ax.set_ylabel(ylabel)
            if quantity == "dh_0":
                ax.set_yscale("symlog", linthresh=1e-6)
        fig.suptitle("Zero-radius floor — identical inputs in every batch row", y=.995)
        save(fig, os.path.join(figdir, "exp_fine_zero_floor.png"))

    # One figure per mode: horizon-resolved transition.
    for mode in ("ar", "loop"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
        for ax, tag in zip(axes.ravel(), TAGS):
            rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and r["r"] > 0]
            if not rr:
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            radii = sorted(set(r["r"] for r in rr))
            for H, alpha in zip(HORIZONS, [.35, .5, .7, .85, 1.0]):
                vals = [med([r[f"win_T{H}"] for r in rr if r["r"] == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=3, lw=1.3, alpha=alpha, label=f"T={H}")
            ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("window-diverged fraction")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, ncol=2, fontsize=7)
        fig.suptitle(f"Fine radius calibration — {mode.upper()}: divergence depends strongly on horizon", y=.995)
        save(fig, os.path.join(figdir, f"exp_fine_{mode}_horizon.png"))

    # LOOP latency: first flip and first completed sustained window.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        rr = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and r["r"] > 0]
        if not rr:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        radii = sorted(set(r["r"] for r in rr))
        for key, label, color in [("med_first", "first flip", "#2ca02c"),
                                  ("med_window_end", "25-in-50 window completed", "#9467bd")]:
            vals = [med([r[key] for r in rr if r["r"] == x]) for x in radii]
            q1 = [med([r["first_q25"] if key == "med_first" else r["window_q25"] for r in rr if r["r"] == x]) for x in radii]
            q3 = [med([r["first_q75"] if key == "med_first" else r["window_q75"] for r in rr if r["r"] == x]) for x in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.5, color=color, label=label)
            ax.fill_between(radii, q1, q3, color=color, alpha=.12)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("steps from prompt")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Closed-loop latency — finding radii with measurable, non-instant divergence", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_loop_latency.png"))

    # Hidden-state growth versus token-level sustained divergence.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        sub = [r for r in fine if r["tag"] == tag and r["r"] > 0]
        if not sub:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        for mode in ("ar", "loop"):
            ss = [r for r in sub if r["mode"] == mode]
            ax.scatter([r["win_T800"] for r in ss], [r["amp"] for r in ss],
                       s=26, alpha=.8, color=COLORS[mode], label=mode.upper())
        ax.set_yscale("log"); ax.set_xlim(-.03, 1.03)
        ax.set_xlabel("window-diverged fraction at T=800")
        ax.set_ylabel("dh(T-1) / dh(0)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Hidden-state growth is not the same measurement as sustained token divergence", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_hidden_vs_token.png"))

    # Hidden-state growth timescales, independent of token-window saturation.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        sub = [r for r in fine if r["tag"] == tag and r["r"] > 0]
        if not sub:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        for mode in ("ar", "loop"):
            ss = [r for r in sub if r["mode"] == mode]
            radii = sorted(set(r["r"] for r in ss))
            for factor, alpha in ((2, .45), (10, .7), (100, 1.0)):
                vals = [med([r[f"t_dh{factor}"] for r in ss if r["r"] == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=2.8, lw=1.2, alpha=alpha,
                        color=COLORS[mode], label=f"{mode.upper()} ×{factor}")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("radius r"); ax.set_ylabel("step reaching dh(t) / dh(0)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.2, ncol=2)
    fig.suptitle("Hidden-state growth timescales across the fine radius grid", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_growth_timescales.png"))

    # Within-token pass growth across the fine radius grid.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        for mode in ("ar", "loop"):
            sub = [r for r in fine if r["tag"] == tag and r["mode"] == mode and r["r"] > 0]
            if not sub:
                continue
            radii = sorted(set(r["r"] for r in sub))
            for when, ls in (("t0", "-"), ("tend", "--")):
                vals = [med([r[f"pass_growth_{when}"] for r in sub if r["r"] == x]) for x in radii]
                ax.plot(radii, vals, ls, marker="o", ms=3, lw=1.3, color=COLORS[mode], label=f"{mode.upper()} {when}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("geometric-mean pass growth")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("Within-token amplification across the fine radius grid", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_pass_growth.png"))

    # ECDF of time to a completed sustained window at the selected radius.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        rr = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and r["r"] > 0]
        if not rr:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        cand = pick_radius(rr, tag)
        rsel = cand["r"]
        for mode in ("ar", "loop"):
            p = run_path(tag, rsel, mode)
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=True)
            w = window_end(z["flips"])
            w = np.sort(w[w >= 0])
            if w.size:
                ax.step(np.r_[0, w], np.arange(len(w) + 1) / len(w), where="post",
                        color=COLORS[mode], lw=1.6, label=mode.upper())
        ax.set_xscale("symlog", linthresh=10); ax.set_ylim(0, 1.03)
        ax.set_xlabel("step by which a 25-in-50 window is complete")
        ax.set_ylabel("fraction of perturbation rows")
        ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Time to sustained divergence — selected intermediate radii", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_window_ecdf.png"))

    # ECDF of first flip, which is not bounded by the 50-step window length.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        rr = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and r["r"] > 0]
        if not rr:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        rsel = pick_radius(rr, tag)["r"]
        for mode in ("ar", "loop"):
            p = run_path(tag, rsel, mode)
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=True)
            fl = z["flips"].astype(bool)
            first = np.sort(fl.argmax(axis=1)[fl.any(axis=1)])
            if first.size:
                ax.step(np.r_[0, first], np.arange(len(first) + 1) / len(first), where="post",
                        color=COLORS[mode], lw=1.6, label=mode.upper())
        ax.set_xscale("symlog", linthresh=10); ax.set_ylim(0, 1.03)
        ax.set_xlabel("first top-1 flip step")
        ax.set_ylabel("fraction of perturbation rows")
        ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Time to first token flip — selected intermediate radii", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_firstflip_ecdf.png"))

    # Selected intermediate radii: absolute and relative hidden-distance curves.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        rr = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and r["r"] > 0]
        if not rr:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        # Choose the closest-to-intermediate radius, preferring a response
        # that is not shared with another requested radius.
        cand = pick_radius(rr, tag)
        rsel = cand["r"]
        for mode in ("ar", "loop"):
            p = run_path(tag, rsel, mode)
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=True)
            dh = np.median(z["dh_read"].astype(float), axis=0)
            ax.plot(np.arange(1, len(dh) + 1), dh, color=COLORS[mode], lw=1.5, label=mode.upper())
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
        ax.set_xlabel("generated-token step"); ax.set_ylabel("median readout distance dh(t)")
        ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Selected non-saturated radii — AR vs LOOP hidden-state response", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_selected_dh.png"))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        rr = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and r["r"] > 0]
        if not rr:
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        rsel = pick_radius(rr, tag)["r"]
        for mode in ("ar", "loop"):
            p = run_path(tag, rsel, mode)
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=True)
            dh = np.median(z["dh_read"].astype(float), axis=0)
            ax.plot(np.arange(1, len(dh) + 1), dh / max(dh[0], 1e-12), color=COLORS[mode], lw=1.5, label=mode.upper())
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
        ax.set_xlabel("generated-token step"); ax.set_ylabel("dh(t) / dh(0)")
        ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Selected non-saturated radii — response normalized to the first step", y=.995)
    save(fig, os.path.join(figdir, "exp_fine_selected_dh_normalized.png"))


def match_figures(rows, root, figdir, plt):
    rr = [r for r in rows if r["phase"] == "match"]
    if not rr:
        return
    # Phase maps: rows=R, columns=r, one panel per checkpoint/mode.
    for quantity, title, fname, cmap in [
        ("win_frac", "window-diverged fraction", "exp_match_win_phase.png", "viridis"),
        ("med_window_end", "median step completing 25-in-50 window", "exp_match_latency_phase.png", "magma"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, (tag, mode) in zip(axes.ravel(), [(t, m) for t in MATCH_TAGS for m in ("ar", "loop")]):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            Rs = sorted(set(r["R"] for r in sub)); radii = sorted(set(r["r"] for r in sub))
            M = np.full((len(Rs), len(radii)), np.nan)
            for i, R in enumerate(Rs):
                for j, r in enumerate(radii):
                    M[i, j] = med([x[quantity] for x in sub if x["R"] == R and x["r"] == r])
            im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap)
            ax.set_xticks(range(len(radii))); ax.set_xticklabels([f"{x:g}" for x in radii])
            ax.set_yticks(range(len(Rs))); ax.set_yticklabels(Rs)
            ax.set_xlabel("radius r"); ax.set_ylabel("loop count R")
            ax.set_title(f"{MATCH_PRETTY[tag]} — {mode.upper()}")
            for i in range(len(Rs)):
                for j in range(len(radii)):
                    if np.isfinite(M[i, j]):
                        val = f"{M[i,j]:.2f}" if quantity == "win_frac" else f"{M[i,j]:.0f}"
                        ax.text(j, i, val, ha="center", va="center", fontsize=7,
                                color="white" if M[i, j] < (np.nanmax(M) * .55 if quantity == "win_frac" else np.nanmax(M) * .55) else "black")
            fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
        fig.suptitle(title + " — matched Inkling trained vs Base", y=.995)
        save(fig, os.path.join(figdir, fname))

    # Win fraction vs r, one line per R, trained solid / Base dashed.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mode in zip(axes, ("ar", "loop")):
        for tag, ls in (("inkling_bf16", "-"), ("inkling_base_bf16", "--")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            for R in sorted(set(r["R"] for r in sub)):
                radii = sorted(set(r["r"] for r in sub if r["R"] == R))
                vals = [med([r["win_frac"] for r in sub if r["R"] == R and r["r"] == x]) for x in radii]
                ax.plot(radii, vals, ls, marker="o", ms=3.5, lw=1.4, label=f"{MATCH_PRETTY[tag]} R={R}")
        ax.set_xlabel("radius r"); ax.set_ylabel("window-diverged fraction"); ax.set_ylim(-.03, 1.03)
        ax.set_title(mode.upper()); ax.legend(frameon=False, fontsize=6.8, ncol=2)
    fig.suptitle("Matched trained/Base comparison — divergence versus radius and loop count", y=.995)
    save(fig, os.path.join(figdir, "exp_match_trained_base_win.png"))

    # Prompt consistency at matched r/R cells.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mode in zip(axes, ("ar", "loop")):
        for tag, color in (("inkling_bf16", "#1f77b4"), ("inkling_base_bf16", "#d62728")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            p0 = {(r["r"], r["R"]): r["win_frac"] for r in sub if r["prompt_idx"] == 0}
            p1 = {(r["r"], r["R"]): r["win_frac"] for r in sub if r["prompt_idx"] == 1}
            keys = sorted(set(p0) & set(p1))
            if keys:
                ax.scatter([p0[k] for k in keys], [p1[k] for k in keys], s=28, alpha=.75,
                           color=color, label=MATCH_PRETTY[tag])
        ax.plot([0, 1], [0, 1], "k--", lw=.8, alpha=.5)
        ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("prompt 0 window-diverged fraction")
        ax.set_ylabel("prompt 1 window-diverged fraction")
        ax.set_title(mode.upper()); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Prompt-to-prompt consistency of matched Inkling runs", y=.995)
    save(fig, os.path.join(figdir, "exp_match_prompt_consistency.png"))

    # Layer x pass contrast at r=30, R=3, prompt 0, LOOP.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tag in zip(axes, MATCH_TAGS):
        p = os.path.join(root, tag, "p0", "match", "r30", "R3", "p0", "loop", "softloop.npz")
        if not os.path.exists(p):
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        z = np.load(p, allow_pickle=True)
        dl = z["dh_lp"].astype(float)[:, :, :, 0]
        M = np.log10(np.maximum(np.median(dl, axis=0), 1e-12))
        layers = z["layers"].tolist()
        im = ax.imshow(M, aspect="auto", cmap="magma")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"p{x}" for x in range(M.shape[1])])
        ax.set_yticks(range(len(layers))); ax.set_yticklabels(layers, fontsize=7)
        ax.set_xlabel("loop pass"); ax.set_ylabel("physical layer")
        ax.set_title(f"{MATCH_PRETTY[tag]} — r=30, R=3")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.02, label="log10 median dh")
    fig.suptitle("Matched trained/Base layer-by-pass response at token 0", y=.995)
    save(fig, os.path.join(figdir, "exp_match_layer_pass.png"))

    # Token diversity and recurrence summaries at R=3.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, quantity, ylabel in ((axes[0], "uniq_top1", "unique reference top-1 tokens"),
                                  (axes[1], "rqa_det", "readout RP DET")):
        for tag, color in (("inkling_bf16", "#1f77b4"), ("inkling_base_bf16", "#d62728")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop" and r["R"] == 3]
            radii = sorted(set(r["r"] for r in sub))
            vals = [med([r[quantity] for r in sub if r["r"] == x]) for x in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, color=color, label=MATCH_PRETTY[tag])
        ax.set_xlabel("radius r"); ax.set_ylabel(ylabel); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Matched trained/Base reference-token and recurrence summaries (R=3)", y=.995)
    save(fig, os.path.join(figdir, "exp_match_token_rqa.png"))

    # Pass growth vs R for each radius.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (tag, when) in zip(axes.ravel(), [(t, w) for t in MATCH_TAGS for w in ("t0", "tend")]):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop"]
        for r in sorted(set(x["r"] for x in sub)):
            Rs = sorted(set(x["R"] for x in sub if x["r"] == r))
            vals = [med([x[f"pass_growth_{when}"] for x in sub if x["r"] == r and x["R"] == R]) for R in Rs]
            ax.plot(Rs, vals, marker="o", ms=3.5, lw=1.3, label=f"r={r:g}")
        ax.set_xlabel("loop count R"); ax.set_ylabel("geometric-mean pass growth")
        ax.set_title(f"{MATCH_PRETTY[tag]} — {when}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Within-token amplification across radius and loop count", y=.995)
    save(fig, os.path.join(figdir, "exp_match_pass_growth.png"))


def rR_figures(rows, figdir, plt):
    rr = [r for r in rows if r["phase"] == "rR"]
    if not rr:
        return
    tags = [t for t in ["ouro14_fp32", "ouro26_fp32", "huginn_fp32"] if any(r["tag"] == t for r in rr)]
    fig, axes = plt.subplots(len(tags), 2, figsize=(12, 4.2 * len(tags)), squeeze=False)
    for i, tag in enumerate(tags):
        for j, mode in enumerate(("ar", "loop")):
            ax = axes[i, j]
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            Rs = sorted(set(r["R"] for r in sub)); radii = sorted(set(r["r"] for r in sub))
            M = np.full((len(Rs), len(radii)), np.nan)
            for a, R in enumerate(Rs):
                for b, r in enumerate(radii):
                    M[a, b] = med([x["win_frac"] for x in sub if x["R"] == R and x["r"] == r])
            im = ax.imshow(M, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks(range(len(radii))); ax.set_xticklabels([f"{x:g}" for x in radii])
            ax.set_yticks(range(len(Rs))); ax.set_yticklabels(Rs)
            ax.set_xlabel("radius r"); ax.set_ylabel("loop count R"); ax.set_title(f"{PRETTY[tag]} — {mode.upper()}")
            for a in range(len(Rs)):
                for b in range(len(radii)):
                    if np.isfinite(M[a,b]):
                        ax.text(b, a, f"{M[a,b]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if M[a,b] < .55 else "black")
            fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
    fig.suptitle("Radius × loop-count phase maps", y=.995)
    save(fig, os.path.join(figdir, "exp_rR_phase_maps.png"))

    fig, axes = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 4.4), squeeze=False)
    for ax, tag in zip(axes.ravel(), tags):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop"]
        for r in sorted(set(x["r"] for x in sub)):
            Rs = sorted(set(x["R"] for x in sub if x["r"] == r))
            for when, ls in (("t0", "-"), ("tend", "--")):
                vals = [med([x[f"pass_growth_{when}"] for x in sub if x["r"] == r and x["R"] == R]) for R in Rs]
                ax.plot(Rs, vals, ls, marker="o", ms=3.5, lw=1.3, label=f"r={r:g} {when}")
        ax.set_xlabel("loop count R"); ax.set_ylabel("geometric-mean pass growth")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("Within-token amplification across radius and loop count", y=.995)
    save(fig, os.path.join(figdir, "exp_rR_pass_growth.png"))

    fig, axes = plt.subplots(len(tags), 2, figsize=(12, 4.2 * len(tags)), squeeze=False)
    for i, tag in enumerate(tags):
        for j, mode in enumerate(("ar", "loop")):
            ax = axes[i, j]
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            for r in sorted(set(x["r"] for x in sub)):
                Rs = sorted(set(x["R"] for x in sub if x["r"] == r))
                vals = [med([x["win_frac"] for x in sub if x["r"] == r and x["R"] == R]) for R in Rs]
                ax.plot(Rs, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
            ax.set_ylim(-.03, 1.03); ax.set_xlabel("loop count R")
            ax.set_ylabel("window-diverged fraction"); ax.set_title(f"{PRETTY[tag]} — {mode.upper()}")
            ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("Divergence versus loop count at fixed radius", y=.995)
    save(fig, os.path.join(figdir, "exp_rR_lines.png"))

    # Ouro adaptive-exit diagnostics.
    ouro = [t for t in tags if t.startswith("ouro")]
    if ouro:
        fig, axes = plt.subplots(len(ouro), 2, figsize=(12, 4.2 * len(ouro)), squeeze=False)
        for i, tag in enumerate(ouro):
            for j, mode in enumerate(("ar", "loop")):
                ax = axes[i, j]
                sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
                for R in sorted(set(x["R"] for x in sub)):
                    radii = sorted(set(x["r"] for x in sub if x["R"] == R))
                    vals = [med([x["exit_exp_ref"] for x in sub if x["R"] == R and x["r"] == r]) for r in radii]
                    ax.plot(radii, vals, marker="o", ms=3.5, lw=1.3, label=f"R={R}")
                ax.set_xscale("log"); ax.set_xlabel("radius r"); ax.set_ylabel("mean expected exit-pass index")
                ax.set_title(f"{PRETTY[tag]} — {mode.upper()}"); ax.legend(frameon=False, fontsize=6.5, ncol=2)
        fig.suptitle("Ouro adaptive-exit response across radius and loop count", y=.995)
        save(fig, os.path.join(figdir, "exp_rR_exit.png"))


def mp_figures(rows, figdir, plt):
    rr = [r for r in rows if r["phase"] == "mp"]
    if not rr:
        return
    for mode in ("ar", "loop"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
        for ax, tag in zip(axes.ravel(), TAGS):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            if not sub:
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            for pi, marker in ((1, "o"), (2, "s")):
                ss = [r for r in sub if r["prompt_idx"] == pi]
                radii = sorted(set(r["r"] for r in ss))
                vals = [med([r["win_T800"] for r in ss if r["r"] == x]) for x in radii]
                ax.plot(radii, vals, marker=marker, ms=3.5, lw=1.3, label=f"prompt {pi}")
            ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("radius r"); ax.set_ylabel("window-diverged fraction")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
        fig.suptitle(f"Prompt replication — {mode.upper()} window divergence at T=800", y=.995)
        save(fig, os.path.join(figdir, f"exp_mp_{mode}_prompts.png"))


def temp_figures(rows, figdir, plt):
    rr = [r for r in rows if r["phase"] in ("temp", "temp_mp", "temp_mp2")]
    if not rr:
        return
    tags = [t for t in ["ouro14_fp32", "ouro26_fp32", "huginn_fp32"] if any(r["tag"] == t for r in rr)]
    for quantity, ylabel, fname in [
        ("win_frac", "window-diverged fraction", "exp_temp_win.png"),
        ("med_first", "median first flip", "exp_temp_latency.png"),
        ("med_window_end", "median window-completion step", "exp_temp_window_latency.png"),
        ("pass_growth_t0", "geometric-mean pass growth at t=0", "exp_temp_pass_growth.png"),
    ]:
        fig, axes = plt.subplots(1, len(tags), figsize=(4.4 * len(tags), 4.6), squeeze=False)
        for ax, tag in zip(axes.ravel(), tags):
            sub = [r for r in rr if r["tag"] == tag]
            for r in sorted(set(x["r"] for x in sub)):
                temps = sorted(set(x["temp"] for x in sub if x["r"] == r))
                vals = [med([x[quantity] for x in sub if x["r"] == r and x["temp"] == t]) for t in temps]
                ax.plot(temps, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
            ax.set_xscale("log"); ax.set_xlabel("feedback temperature")
            ax.set_ylabel(ylabel); ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
            if quantity in ("med_first", "med_window_end"):
                ax.set_yscale("symlog", linthresh=10)
            if quantity == "win_frac":
                ax.set_ylim(-.03, 1.03)
        fig.suptitle(f"LOOP feedback-temperature sweep — {ylabel}", y=.995)
        save(fig, os.path.join(figdir, fname))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(REPO / "results" / "looped_expanded"))
    ap.add_argument("--out-dir", default=str(REPO / "results" / "looped_expanded" / "analysis"))
    ap.add_argument("--fig-dir", default=str(REPO / "results" / "looped_expanded" / "figures"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.fig_dir, exist_ok=True)
    runs = discover(args.runs_root)
    print("discovered", len(runs), "runs", {p: sum(r["phase"] == p for r in runs) for p in ["fine", "ultrafine", "match", "rR", "rR_extra", "rR_extra2", "mp", "mp_radius", "temp", "temp_confirm", "temp_R2", "temp_R2_mp", "temp_mp", "temp_mp2", "temp_seed", "rand_init", "rand_init_seed", "seed_rep"]})
    rows = []
    for i, r in enumerate(runs):
        try:
            rows.append(analyze(r["path"], r["phase"], r["tag"], r["mode"], r["r"], r["R"], r["pi"]))
        except Exception as e:
            print("ERR", r["path"], repr(e))
        if (i + 1) % 20 == 0:
            print("analyzed", i + 1, flush=True)
    write_csv(os.path.join(args.out_dir, "expanded_summary.csv"), rows)
    plt = setup_mpl()
    fine_figures(rows, args.runs_root, args.fig_dir, plt)
    match_figures(rows, args.runs_root, args.fig_dir, plt)
    rR_figures(rows, args.fig_dir, plt)
    mp_figures(rows, args.fig_dir, plt)
    temp_figures(rows, args.fig_dir, plt)
    print("wrote", len(rows), "rows and figures to", args.fig_dir)


if __name__ == "__main__":
    main()
