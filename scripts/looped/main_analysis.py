"""Analyse the main five-mode runs, random-init controls and R-sweeps.

Reads saved softloop.npz files from results/looped and writes
  results/looped/analysis/main_summary.csv
  results/looped/figures/main_*.png
  results/looped/figures/rsweep_*.png
Usage: python scripts/looped/main_analysis.py [--runs-root results/looped]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from chaos_llm.rp.metrics import (compute_rqa, detect_loop_onset,  # noqa: E402
                                  pairwise_distance, threshold_matrix)

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32",
        "sensenova_bf16", "inkling_bf16", "inkling_base_bf16"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B (FP32)",
    "ouro26_fp32": "Ouro-2.6B (FP32)",
    "huginn_fp32": "Huginn-0125 (FP32)",
    "sensenova_bf16": "SenseNova-Loop-9B (bf16)",
    "inkling_bf16": "Inkling-2-Mini (bf16)",
    "inkling_base_bf16": "Inkling-2-Mini-Base (bf16)",
}
COLORS = {
    "ouro14_fp32": "#1f77b4", "ouro26_fp32": "#2ca02c", "huginn_fp32": "#d62728",
    "sensenova_bf16": "#9467bd", "inkling_bf16": "#ff7f0e", "inkling_base_bf16": "#8c564b",
}
MODE_COLORS = {"ar": "#1f77b4", "tf": "#ff7f0e", "loop": "#2ca02c",
               "replay": "#d62728", "crn": "#9467bd"}
MODE_ORDER = ["ar", "tf", "loop", "replay", "crn"]
RR = 0.03
THEILER = 1


def window_stats(flips, win=50, need=25):
    """flips: [K,T] 0/1. Returns per-row arrays any, win, first, tdiv, lastflip."""
    fl = np.asarray(flips, dtype=bool)
    K, T = fl.shape
    anyf = fl.any(axis=1)
    first = np.where(anyf, fl.argmax(axis=1), -1)
    last = np.array([T - 1 - np.argmax(fl[k][::-1]) if anyf[k] else -1 for k in range(K)])
    if T < win:
        winf = fl.sum(axis=1) >= min(need, max(1, int(0.5 * T)))
        tdiv = np.where(winf, first, -1)
    else:
        c = np.concatenate([np.zeros((K, 1), dtype=int), np.cumsum(fl.astype(int), axis=1)], axis=1)
        counts = c[:, win:] - c[:, :-win]
        hit = counts >= need
        winf = hit.any(axis=1)
        tdiv = np.where(winf, hit.argmax(axis=1), -1)
    return anyf, winf, first, tdiv, last


def med(arr, mask=None):
    a = np.asarray(arr, float)
    if mask is not None:
        a = a[mask]
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else np.nan


def discover(runs_root):
    runs = []
    for tag in TAGS:
        for mode in MODE_ORDER:
            p = os.path.join(runs_root, tag, "p0", "main", mode)
            if os.path.exists(os.path.join(p, "softloop.npz")):
                runs.append(dict(tag=tag, phase="main", mode=mode, pi=0, R=None, dir=p))
            p = os.path.join(runs_root, tag, "rand", "p0", "main", mode)
            if os.path.exists(os.path.join(p, "softloop.npz")):
                runs.append(dict(tag=tag, phase="main_rand", mode=mode, pi=0, R=None, dir=p))
        for d in sorted(glob.glob(os.path.join(runs_root, tag, "p0", "rsweep", "R*", "*"))):
            if os.path.exists(os.path.join(d, "softloop.npz")):
                mode = os.path.basename(d)
                R = int(os.path.basename(os.path.dirname(d))[1:])
                runs.append(dict(tag=tag, phase="rsweep", mode=mode, pi=0, R=R, dir=d))
    return runs


def analyze_run(r):
    d = r["dir"]
    meta = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "softloop.npz"), allow_pickle=True)
    fl = z["flips"]
    dh = z["dh_read"]
    K, T = fl.shape
    R = int(z["R"]) if "R" in z.files else int(meta.get("R", 1))
    layers = z["layers"].tolist() if "layers" in z.files else []
    anyf, winf, first, tdiv, last = window_stats(fl)
    row = dict(
        tag=r["tag"], phase=r["phase"], mode=r["mode"], prompt_idx=r["pi"], R=R,
        r=float(meta.get("r", np.nan)), K=K, T=T, dtype=meta.get("dtype", ""),
        random_init=bool(meta.get("random_init", False)),
        wall_s=meta.get("wall_s", np.nan), n_layers=meta.get("n_layers", 0),
        hidden_size=meta.get("hidden_size", 0),
        any_frac=float(anyf.mean()), win_frac=float(winf.mean()),
        med_first=med(first, first >= 0), med_tdiv=med(tdiv, tdiv >= 0),
        med_last=med(last, last >= 0),
        flip_rate=float(fl.mean()),
    )
    # matched horizon 250 (for trained vs random-init comparison)
    T0 = min(T, 250)
    a0, w0, f0, td0, _ = window_stats(fl[:, :T0])
    row["any_frac_250"] = float(a0.mean())
    row["win_frac_250"] = float(w0.mean())
    row["med_first_250"] = med(f0, f0 >= 0)
    # distance summaries
    for nm, t in (("t0", 0), ("t1", 1), ("t2", 2), ("t5", 5), ("t10", 10),
                  ("t20", 20), ("t50", 50), ("t100", 100), ("t200", 200), ("tend", T - 1)):
        row[f"dh_{nm}"] = med(dh[:, min(t, T - 1)])
    row["dh_peak"] = med(dh.max(axis=1))
    row["dh_peak_rowmax"] = float(np.nanmax(dh))
    row["amp_end0"] = row["dh_tend"] / max(row["dh_t0"], 1e-12)
    row["amp_peak0"] = row["dh_peak"] / max(row["dh_t0"], 1e-12)
    hn = z["hn_read"]
    row["hn0"] = float(hn[0]); row["hn_end"] = float(hn[-1]); row["hn_med"] = float(np.median(hn))
    row["dh_rel0"] = row["dh_t0"] / max(row["hn0"], 1e-12)
    row["dh_rel_end"] = row["dh_tend"] / max(row["hn_end"], 1e-12)
    row["dh_rel_peak"] = row["dh_peak"] / max(row["hn_med"], 1e-12)
    # log-linear growth rate of dh over early horizon (fit log dh_med vs t where > dh0*1.2)
    dm = np.median(dh, axis=0)
    tgrid = np.arange(T)
    lo = max(2, min(40, T // 2))
    sel = np.isfinite(dm) & (dm > max(dm[0] * 1.5, 1e-12))
    if sel.sum() >= 5:
        tt = tgrid[sel][:lo]
        yy = np.log(dm[sel][:lo])
        row["early_log_slope"] = float(np.polyfit(tt, yy, 1)[0])
    else:
        row["early_log_slope"] = np.nan
    # reference token stream stats
    tr = z["top1_ref"]
    uniq = np.unique(tr)
    row["uniq_top1"] = int(uniq.size)
    row["uniq_frac"] = float(uniq.size / T)
    if uniq.size:
        cnt = np.array([np.sum(tr == u) for u in uniq], float)
        p = cnt / cnt.sum()
        row["top1_entropy"] = float(-np.sum(p * np.log(p)))
    row["m_ref_mean"] = float(np.mean(z["m_ref"]))
    row["m_ref_med"] = float(np.median(z["m_ref"]))
    row["ent_ref_mean"] = float(np.mean(z["ent_ref"]))
    for k in ("m_rows", "ent_rows"):
        if k in z.files:
            row[f"{k}_mean"] = float(np.mean(z[k]))
    li = detect_loop_onset(token_ids=tr)
    row["loop_detected"] = int(bool(li.get("has_loop")))
    row["loop_period"] = int(li["period"]) if li.get("period") else ""
    row["loop_onset"] = int(li["onset_idx"]) if li.get("onset_idx") is not None else ""
    # RQA of reference readout state (cosine RP, RR=0.03). Random controls
    # are run with save_states=false, so they intentionally have no h_ref_read.
    if "h_ref_read" in z.files and z["h_ref_read"].size:
        hr = z["h_ref_read"].astype(np.float32)
        D = pairwise_distance(hr, metric="cosine")
        Rp, _ = threshold_matrix(D, target_rr=RR, method="quantile", theiler=THEILER)
        q = compute_rqa(Rp, theiler=THEILER)
        row.update(rqa_det=q["det"], rqa_lam=q["lam"], rqa_entr=q["entr"],
                   rqa_lmean=q["l_mean"], rqa_lmax=q["l_max"], rqa_tt=q["tt"])
    else:
        row.update(rqa_det=np.nan, rqa_lam=np.nan, rqa_entr=np.nan,
                   rqa_lmean=np.nan, rqa_lmax=np.nan, rqa_tt=np.nan)
    # exit statistics for gated models (Ouro)
    if "exit_pdf_rows" in z.files and z["exit_pdf_rows"].size:
        ep = z["exit_pdf_rows"]  # [K+1,R,T]
        exp_rows = np.sum(ep * np.arange(R)[None, :, None], axis=1)  # [K+1,T]
        row["exit_exp_mean_ref"] = float(np.mean(exp_rows[0]))
        row["exit_exp_mean_rows"] = float(np.mean(exp_rows[1:]))
        row["exit_shift_mean"] = float(np.mean(np.abs(exp_rows[1:] - exp_rows[:1])))
        # pass of max exit probability
        pk = np.argmax(ep, axis=1)
        row["exit_argmax_shift_mean"] = float(np.mean(np.abs(pk[1:] - pk[:1])))
    else:
        row["exit_exp_mean_ref"] = row["exit_exp_mean_rows"] = np.nan
        row["exit_shift_mean"] = row["exit_argmax_shift_mean"] = np.nan
    # pass-level perturbation distance dh_pass[K,R,T]
    if "dh_pass" in z.files and z["dh_pass"].size:
        dp = z["dh_pass"].astype(float)  # [K,R,T]
        for p in range(R):
            row[f"pass_t0_p{p}"] = med(dp[:, p, 0])
            row[f"pass_t10_p{p}"] = med(dp[:, p, min(10, T - 1)])
            row[f"pass_tend_p{p}"] = med(dp[:, p, -1])
        grows0, growse = [], []
        for p in range(R - 1):
            a = dp[:, p + 1, 0]; b = dp[:, p, 0]
            ok = np.isfinite(a) & np.isfinite(b) & (b > 1e-12)
            grows0.append(med(a[ok] / b[ok]) if ok.any() else np.nan)
            a = dp[:, p + 1, -1]; b = dp[:, p, -1]
            ok = np.isfinite(a) & np.isfinite(b) & (b > 1e-12)
            growse.append(med(a[ok] / b[ok]) if ok.any() else np.nan)
            row[f"passgrow_t0_p{p}"] = grows0[-1]
            row[f"passgrow_tend_p{p}"] = growse[-1]
        # geometric mean growth per pass
        g0 = np.array([g for g in grows0 if np.isfinite(g)])
        ge = np.array([g for g in growse if np.isfinite(g)])
        row["pass_growth_geom_t0"] = float(np.exp(np.mean(np.log(g0)))) if g0.size else np.nan
        row["pass_growth_geom_tend"] = float(np.exp(np.mean(np.log(ge)))) if ge.size else np.nan
        # token-averaged pass growth at early steps (t=0..10)
        tsl = slice(0, min(10, T))
        seg = []
        for p in range(R - 1):
            a = dp[:, p + 1, tsl]; b = dp[:, p, tsl]
            ok = np.isfinite(a) & np.isfinite(b) & (b > 1e-12)
            if ok.any():
                seg.append(np.median(a[ok] / b[ok]))
        row["pass_growth_geom_t10"] = float(np.exp(np.mean(np.log(seg)))) if seg else np.nan
    # reference pass-state dynamics h_ref_pass[R,T,D]
    if "h_ref_pass" in z.files and z["h_ref_pass"].size:
        hp = z["h_ref_pass"].astype(np.float32)
        nrm = np.linalg.norm(hp, axis=-1)  # [R,T]
        for p in range(R):
            row[f"href_norm_p{p}"] = float(np.median(nrm[p]))
        cos_succ, rel_succ = [], []
        for p in range(R - 1):
            a, b = hp[p], hp[p + 1]
            c = np.sum(a * b, -1) / np.maximum(nrm[p] * nrm[p + 1], 1e-9)
            cos_succ.append(float(np.median(c)))
            rel = np.linalg.norm(b - a, axis=-1) / np.maximum(nrm[p], 1e-9)
            rel_succ.append(float(np.median(rel)))
            row[f"href_cos_p{p}_p{p+1}"] = cos_succ[-1]
            row[f"href_rel_p{p}_p{p+1}"] = rel_succ[-1]
        a, b = hp[0], hp[-1]
        c = np.sum(a * b, -1) / np.maximum(nrm[0] * nrm[-1], 1e-9)
        row["href_cos_firstlast"] = float(np.median(c))
        row["href_rel_firstlast"] = float(np.median(np.linalg.norm(b - a, axis=-1) /
                                                    np.maximum(nrm[0], 1e-9)))
        if R > 1:
            row["href_norm_growth"] = float(np.median(nrm[-1]) / max(np.median(nrm[0]), 1e-9))
        # token step change of last-pass state
        if T > 1:
            dd = np.linalg.norm(hp[-1, 1:] - hp[-1, :-1], axis=-1) / np.maximum(nrm[-1, :-1], 1e-9)
            row["href_token_step_rel"] = float(np.median(dd))
    # layer-resolved dh_lp[K,nl,R,T]
    if "dh_lp" in z.files and z["dh_lp"].size:
        dl = z["dh_lp"].astype(float)  # [K,nl,R,T]
        nl = dl.shape[1]
        row["n_probe_layers"] = nl
        for li in range(nl):
            lname = int(layers[li]) if li < len(layers) else li
            row[f"lp_t0_L{lname}"] = med(dl[:, li, 0, 0])
            row[f"lp_t10_L{lname}"] = med(dl[:, li, 0, min(10, T - 1)])
            if R > 1:
                a = dl[:, li, 0, 0]; b = dl[:, li, -1, 0]
                ok = np.isfinite(a) & np.isfinite(b) & (a > 1e-12)
                row[f"lp_grow_p0last_L{lname}"] = float(np.median(b[ok] / a[ok])) if ok.any() else np.nan
        # fixed vector of medians for plotting heatmaps is recomputed from npz later
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=os.path.join(REPO, "results", "looped"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "looped", "analysis"))
    ap.add_argument("--fig-dir", default=os.path.join(REPO, "results", "looped", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    runs = discover(args.runs_root)
    print("discovered", len(runs), "runs:",
          {ph: sum(1 for r in runs if r["phase"] == ph) for ph in ("main", "main_rand", "rsweep")})
    rows = []
    failures = []
    cache = {}
    for r in runs:
        try:
            row = analyze_run(r)
        except Exception as e:
            print("ERR", r["dir"], repr(e))
            failures.append((r["dir"], repr(e)))
            continue
        rows.append(row)
        cache[(r["tag"], r["phase"], r["mode"], r["R"])] = r["dir"]
    if failures:
        raise RuntimeError(f"{len(failures)} discovered runs failed analysis; see ERR lines above")
    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(args.out_dir, "main_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.join(args.out_dir, "main_summary.csv"))
    for ph in ("main", "main_rand", "rsweep"):
        rr = [r for r in rows if r["phase"] == ph]
        print(f"--- {ph} ({len(rr)})")
        for r in sorted(rr, key=lambda x: (TAGS.index(x["tag"]), x["R"] or 0, MODE_ORDER.index(x["mode"]))):
            print(f"{r['tag']:18s} R={str(r['R'] or ''):>2s} {r['mode']:6s} T={r['T']:3d} K={r['K']:2d} "
                  f"any={r['any_frac']:.2f} win={r['win_frac']:.2f} medT={r['med_first'] if np.isfinite(r['med_first']) else -1:5.0f} "
                  f"dh0={r['dh_t0']:7.2f} dhend={r['dh_tend']:7.2f} amp={r['amp_end0']:6.2f} "
                  f"uniq={r['uniq_top1']:3d} loop={r['loop_detected']}/{r['loop_period']} det={r['rqa_det']:.2f}")
    if rows:
        make_figures(rows, args.runs_root, args.fig_dir)


def _load(run_dir):
    z = np.load(os.path.join(run_dir, "softloop.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    return z, meta


def make_figures(rows, runs_root, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, ListedColormap

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 160, "font.size": 9.2,
        "axes.titlesize": 10, "axes.labelsize": 9.2, "legend.fontsize": 7.5,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    by = {}
    for row in rows:
        by[(row["tag"], row["phase"], row["mode"], row["R"])] = row
    main_rows = {(r["tag"], r["mode"]): r for r in rows if r["phase"] == "main"}
    rand_rows = {(r["tag"], r["mode"]): r for r in rows if r["phase"] == "main_rand"}

    # ---------- A: mode overview grouped bars ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    x = np.arange(len(MODE_ORDER)); wd = 0.38
    for ax, tag in zip(axes.ravel(), TAGS):
        anyv = [main_rows.get((tag, m), {}).get("any_frac", np.nan) for m in MODE_ORDER]
        winv = [main_rows.get((tag, m), {}).get("win_frac", np.nan) for m in MODE_ORDER]
        ax.bar(x - wd / 2, anyv, wd, label="any top-1 flip", color="#9ecae1", edgecolor="#1f77b4")
        ax.bar(x + wd / 2, winv, wd, label="window-diverged", color="#1f77b4")
        for xi, v in zip(x + wd / 2, winv):
            if np.isfinite(v):
                ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in MODE_ORDER])
        ax.set_ylim(0, 1.12)
        ax.set_title(PRETTY[tag])
        ax.set_ylabel("fraction of perturbation rows")
        ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    fig.suptitle("Main runs (prompt 0, trained weights): top-1 divergence by feedback mode", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_mode_overview.png")); plt.close(fig)

    # ---------- B: survival curves of first flip ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAGS):
        for mode in MODE_ORDER:
            r = main_rows.get((tag, mode))
            if r is None:
                continue
            d = os.path.join(runs_root, tag, "p0", "main", mode)
            z, _ = _load(d)
            fl = z["flips"].astype(bool)
            K, T = fl.shape
            anyf, _, first, _, _ = window_stats(fl)
            ts = np.arange(T + 1)
            surv = np.ones(T + 1)
            if anyf.any():
                firsts = first[anyf]
                # fraction of all rows not yet flipped at each t
                surv = np.array([1.0 - np.mean(firsts <= t) for t in ts])
            ax.plot(ts, surv, color=MODE_COLORS[mode], lw=1.5, label=mode.upper())
        ax.set_xlabel("token step t"); ax.set_ylabel("fraction of rows without a flip yet")
        ax.set_ylim(-0.03, 1.03); ax.set_title(PRETTY[tag])
        ax.legend(frameon=False, fontsize=6.8)
    fig.suptitle("Time to first top-1 flip (each row = one perturbation direction)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_flip_survival.png")); plt.close(fig)

    # ---------- C: median readout distance vs time ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAGS):
        for mode in MODE_ORDER:
            r = main_rows.get((tag, mode))
            if r is None:
                continue
            z, _ = _load(os.path.join(runs_root, tag, "p0", "main", mode))
            dm = np.median(z["dh_read"], axis=0)
            ax.plot(np.arange(len(dm)), dm, color=MODE_COLORS[mode], lw=1.4, label=mode.upper())
        ax.set_yscale("log"); ax.set_xlabel("token step t")
        ax.set_ylabel("median hidden distance dh(t)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.8)
    fig.suptitle("Perturbation growth of the readout hidden state (median over rows)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_dh_curves.png")); plt.close(fig)

    # ---------- D: flip rasters ----------
    fig, axes = plt.subplots(len(TAGS), len(MODE_ORDER), figsize=(15, 10.5), squeeze=False)
    for i, tag in enumerate(TAGS):
        for j, mode in enumerate(MODE_ORDER):
            ax = axes[i, j]
            r = main_rows.get((tag, mode))
            if r is None:
                ax.axis("off"); continue
            z, _ = _load(os.path.join(runs_root, tag, "p0", "main", mode))
            fl = z["flips"].astype(np.uint8)
            ax.imshow(fl, aspect="auto", cmap=ListedColormap(["#f7f7f7", "#111111"]),
                      interpolation="nearest", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(mode.upper(), fontsize=10)
            if j == 0:
                ax.set_ylabel(PRETTY[tag], fontsize=7.5)
                ax.set_yticks([0, fl.shape[0] - 1]); ax.set_yticklabels(["row 1", f"row {fl.shape[0]}"], fontsize=6)
                ax.set_ylabel(PRETTY[tag], fontsize=7.5)
            ax.set_xlabel(f"T={r['T']}  win-div={r['win_frac']:.2f}", fontsize=6.5)
    fig.suptitle("Top-1 flip rasters (black = perturbed row differs from reference; rows = directions, x = step)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_flip_rasters.png")); plt.close(fig)

    # ---------- E: trained vs random-init (matched 250 steps) ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAGS):
        tr = [main_rows.get((tag, m), {}).get("win_frac_250", np.nan) for m in MODE_ORDER]
        rd = [rand_rows.get((tag, m), {}).get("win_frac_250", np.nan) for m in MODE_ORDER]
        ax.bar(x - wd / 2, tr, wd, label="trained", color="#1f77b4")
        ax.bar(x + wd / 2, rd, wd, label="random-init", color="#fdae6b", edgecolor="#d9670f")
        for xi, v in zip(x + wd / 2, rd):
            if np.isfinite(v):
                ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in MODE_ORDER])
        ax.set_ylim(0, 1.12); ax.set_title(PRETTY[tag])
        ax.set_ylabel("window-diverged fraction (first 250 steps)")
        ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    fig.suptitle("Trained weights vs random-init control (matched horizon: first 250 steps of each run)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_rand_vs_trained.png")); plt.close(fig)

    # ---------- F: pass-resolved perturbation growth (loop vs ar) ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAGS):
        for mode, ls in (("ar", "--"), ("loop", "-")):
            r = main_rows.get((tag, mode))
            if r is None:
                continue
            z, _ = _load(os.path.join(runs_root, tag, "p0", "main", mode))
            dp = z["dh_pass"].astype(float)
            K, R, T = dp.shape
            p = np.arange(R)
            g0 = [np.nanmedian(dp[:, pi, 0] / np.maximum(dp[:, 0, 0], 1e-12)) for pi in range(R)]
            gt = [np.nanmedian(dp[:, pi, -1] / np.maximum(dp[:, 0, -1], 1e-12)) for pi in range(R)]
            ax.plot(p, g0, marker="o", ms=4, ls=ls, color=MODE_COLORS[mode],
                    label=f"{mode.upper()} t=0")
            ax.plot(p, gt, marker="s", ms=3.5, ls=ls, color=MODE_COLORS[mode], alpha=0.55,
                    label=f"{mode.upper()} t=T")
        ax.set_yscale("log"); ax.axhline(1.0, color="k", lw=0.7, alpha=0.5)
        ax.set_xlabel("loop pass p (0 = first pass)")
        ax.set_ylabel("median dh_pass(p) / dh_pass(0)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.5)
    fig.suptitle("Within-token amplification: perturbation distance at each loop pass relative to pass 0", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_pass_amplification.png")); plt.close(fig)

    # ---------- G: layer x pass heatmap of dh_lp at t=0 (loop mode) ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, tag in zip(axes.ravel(), TAGS):
        r = main_rows.get((tag, "loop"))
        if r is None:
            ax.axis("off"); continue
        z, _ = _load(os.path.join(runs_root, tag, "p0", "main", "loop"))
        dl = z["dh_lp"].astype(float)  # [K,nl,R,T]
        layers = z["layers"].tolist()
        K, nl, R, T = dl.shape
        M = np.array([[np.nanmedian(dl[:, li, pi, 0]) for pi in range(R)] for li in range(nl)])
        im = ax.imshow(np.log10(np.maximum(M, 1e-3)), aspect="auto", origin="lower",
                       cmap="magma", interpolation="nearest")
        ax.set_xticks(range(R)); ax.set_xticklabels([f"p{p}" for p in range(R)])
        ax.set_yticks(range(nl)); ax.set_yticklabels([str(l) for l in layers], fontsize=6.5)
        ax.set_xlabel("loop pass p"); ax.set_ylabel("probed layer")
        ax.set_title(PRETTY[tag]); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="log10 median dh")
    fig.suptitle("Layer x pass perturbation distance at token 0, closed-loop mode (log10, median over rows)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_layer_pass_heatmap_loop.png")); plt.close(fig)

    # ---------- H: reference pass-state geometry and reference token diversity ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, tag in zip(axes.ravel(), TAGS):
        for mode in ("ar", "loop", "replay", "crn"):
            r = main_rows.get((tag, mode))
            if r is None:
                continue
            z, _ = _load(os.path.join(runs_root, tag, "p0", "main", mode))
            hp = z["h_ref_pass"].astype(np.float32)  # [R,T,D]
            R = hp.shape[0]
            if R < 2:
                continue
            nrm = np.linalg.norm(hp, axis=-1)
            cs = []
            for p in range(R - 1):
                c = np.sum(hp[p] * hp[p + 1], -1) / np.maximum(nrm[p] * nrm[p + 1], 1e-9)
                cs.append(np.median(c))
            ax.plot(range(1, R), cs, marker="o", ms=4, color=MODE_COLORS[mode], label=mode.upper())
        Rmax = max([int(main_rows[(tag, m)]["R"]) for m in ("ar", "loop", "replay", "crn")
                    if (tag, m) in main_rows] or [4])
        ax.set_ylim(-0.05, 1.02); ax.axhline(0, color="k", lw=0.6, alpha=0.4)
        ax.set_xlim(0.5, max(1.5, Rmax - 0.5)); ax.set_xticks(range(1, Rmax))
        ax.set_xlabel("pass boundary p -> p+1")
        ax.set_ylabel("median cosine(h_ref(p), h_ref(p+1))")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.5)
    fig.suptitle("Reference hidden state rotation across loop passes within one token", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_ref_pass_cosine.png")); plt.close(fig)

    # ---------- I: reference token uniqueness / loop collapse ----------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    wbar = 0.8 / len(TAGS)
    for ti, tag in enumerate(TAGS):
        vals = [main_rows.get((tag, m), {}).get("uniq_frac", np.nan) for m in MODE_ORDER]
        ax.bar(x + (ti - (len(TAGS) - 1) / 2) * wbar, vals, wbar, color=COLORS[tag], label=PRETTY[tag])
    ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in MODE_ORDER])
    ax.set_ylabel("unique reference top-1 tokens / T")
    ax.set_title("Reference token diversity (T=400)")
    ax.legend(frameon=False, fontsize=6.2, ncol=2)
    ax = axes[1]
    for ti, tag in enumerate(TAGS):
        vals = [1.0 if main_rows.get((tag, m), {}).get("loop_detected", 0) == 1 else 0.0 for m in MODE_ORDER]
        ax.bar(x + (ti - (len(TAGS) - 1) / 2) * wbar, vals, wbar, color=COLORS[tag], label=PRETTY[tag])
    ax.set_xticks(x); ax.set_xticklabels([m.upper() for m in MODE_ORDER])
    ax.set_ylabel("fraction of runs with detected terminal loop")
    ax.set_title("Token limit-cycle detection")
    fig.suptitle("Reference-token diversity and terminal loops by feedback mode", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "main_ref_token_collapse.png")); plt.close(fig)

    # ---------- R-sweeps ----------
    rs = [r for r in rows if r["phase"] == "rsweep"]
    if rs:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, tag in zip(axes.ravel(), TAGS):
            rr = [r for r in rs if r["tag"] == tag]
            for mode in ("ar", "loop"):
                m = sorted([r for r in rr if r["mode"] == mode], key=lambda r: r["R"])
                if not m:
                    continue
                ax.plot([r["R"] for r in m], [r["win_frac"] for r in m], marker="o", ms=4.5,
                        lw=1.4, color=MODE_COLORS[mode], label=f"{mode.upper()} window-div")
                ax.plot([r["R"] for r in m], [r["any_frac"] for r in m], marker="o", ms=3,
                        lw=0.9, ls=":", color=MODE_COLORS[mode], alpha=0.7,
                        label=f"{mode.upper()} any flip")
            ax.set_ylim(-0.05, 1.08); ax.set_xlabel("loop count / recurrence steps R")
            ax.set_ylabel("fraction of rows")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.5)
        fig.suptitle("R-sweep at calibrated radius: divergence vs loop depth R", y=0.995)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "rsweep_divergence_vs_R.png")); plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, tag in zip(axes.ravel(), TAGS):
            rr = [r for r in rs if r["tag"] == tag]
            for mode in ("ar", "loop"):
                m = sorted([r for r in rr if r["mode"] == mode], key=lambda r: r["R"])
                if not m:
                    continue
                xs = [r["R"] for r in m if np.isfinite(r["med_tdiv"])]
                ys = [r["med_tdiv"] for r in m if np.isfinite(r["med_tdiv"])]
                if xs:
                    ax.plot(xs, ys, marker="o", ms=4.5, lw=1.4, color=MODE_COLORS[mode],
                            label=f"{mode.upper()} median window onset")
                xs = [r["R"] for r in m if np.isfinite(r["med_first"])]
                ys = [r["med_first"] for r in m if np.isfinite(r["med_first"])]
                if xs:
                    ax.plot(xs, ys, marker="s", ms=3.5, lw=1.0, ls="--", color=MODE_COLORS[mode],
                            alpha=0.75, label=f"{mode.upper()} median first flip")
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_xlabel("loop count / recurrence steps R")
            ax.set_ylabel("steps from prompt (symlog)")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.2)
        fig.suptitle("R-sweep: latency of divergence vs loop depth", y=0.995)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "rsweep_latency_vs_R.png")); plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, tag in zip(axes.ravel(), TAGS):
            rr = [r for r in rs if r["tag"] == tag]
            for mode in ("ar", "loop"):
                m = sorted([r for r in rr if r["mode"] == mode], key=lambda r: r["R"])
                if not m:
                    continue
                ax.plot([r["R"] for r in m], [r["pass_growth_geom_t0"] for r in m],
                        marker="o", ms=4.5, lw=1.4, color=MODE_COLORS[mode],
                        label=f"{mode.upper()} t=0 growth")
                ax.plot([r["R"] for r in m], [r["pass_growth_geom_tend"] for r in m],
                        marker="s", ms=3.5, lw=1.0, ls="--", color=MODE_COLORS[mode],
                        alpha=0.7, label=f"{mode.upper()} t=T growth")
            ax.axhline(1.0, color="k", lw=0.7, alpha=0.5)
            ax.set_xlabel("loop count / recurrence steps R")
            ax.set_ylabel("geometric-mean pass growth ratio")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.2)
        fig.suptitle("R-sweep: per-pass amplification of the perturbation", y=0.995)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "rsweep_pass_growth_vs_R.png")); plt.close(fig)
    print("main figures written to", fig_dir)


if __name__ == "__main__":
    main()
