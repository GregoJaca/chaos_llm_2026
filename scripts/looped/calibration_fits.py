"""Calibration analysis: divergence curves, initial-response scaling, fits, figures.

Reads the pulled calibration sweep directories under results/looped/<tag>/p0/sweep
(and inkling .../sweep_lh for the long-horizon check), writes
  results/looped/analysis/calibration_runs.csv
  results/looped/analysis/calibration_fits.csv
and PNG figures under results/looped/figures/.

Usage: python scripts/looped/calibration_fits.py [--runs-root results/looped]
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

from chaos_llm.curvefit import fit_curve  # noqa: E402

MODELS = [
    ("ouro14_fp32", "Ouro-1.4B", "sweep"),
    ("ouro26_fp32", "Ouro-2.6B", "sweep"),
    ("huginn_fp32", "Huginn-0125", "sweep"),
    ("sensenova_bf16", "SenseNova-Loop-9B", "sweep"),
    ("inkling_bf16", "Inkling-2-Mini", "sweep"),
    ("inkling_base_bf16", "Inkling-2-Mini-Base", "sweep"),
]
COLORS = {
    "ouro14_fp32": "#1f77b4",
    "ouro26_fp32": "#2ca02c",
    "huginn_fp32": "#d62728",
    "sensenova_bf16": "#9467bd",
    "inkling_bf16": "#ff7f0e",
    "inkling_base_bf16": "#8c564b",
}


def window_stats(f, win=50, need=25):
    """f: [T] bool flips. Return (any_flip, window_diverged, first_flip, t_div)."""
    f = np.asarray(f, dtype=bool)
    T = f.size
    anyf = bool(f.any())
    first = int(np.argmax(f)) if anyf else None
    if T < win:
        ok = bool(f.sum() >= min(need, max(1, int(0.5 * T))))
        tdiv = first if ok else None
        return anyf, ok, first, tdiv
    c = np.concatenate([[0], np.cumsum(f.astype(int))])
    hits = np.flatnonzero((c[win:] - c[:-win]) >= need)
    ok = bool(hits.size > 0)
    tdiv = int(hits[0]) if ok else None
    return anyf, ok, first, tdiv


def load_one(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "softloop.npz"), allow_pickle=True)
    fl = z["flips"]
    dh = z["dh_read"]
    K, T = fl.shape
    st = [window_stats(fl[k]) for k in range(K)]
    anyf = np.array([s[0] for s in st], float)
    winf = np.array([s[1] for s in st], float)
    firsts = [s[2] for s in st if s[2] is not None]
    tdivs = [s[3] for s in st if s[3] is not None]
    return dict(
        model=meta.get("model", ""), family=meta.get("family", ""),
        dtype=meta.get("dtype", ""), mode=meta.get("mode", ""),
        r=float(meta.get("r", np.nan)), R=int(meta.get("R", 0)), K=K, T=T,
        any_frac=float(anyf.mean()), win_frac=float(winf.mean()),
        med_first=float(np.median(firsts)) if firsts else np.nan,
        med_tdiv=float(np.median(tdivs)) if tdivs else np.nan,
        dh0=float(np.median(dh[:, 0])), dh0max=float(dh[:, 0].max()),
        dh5=float(np.median(dh[:, min(5, T - 1)])),
        dh10=float(np.median(dh[:, min(10, T - 1)])),
        dhend=float(np.median(dh[:, -1])),
        dir=d,
    )


def collect_sweep(root, tag, sub):
    """Return list of row dicts for <root>/<tag>/p0/<sub>/<mode>/r*."""
    rows = []
    for mode in ("ar", "loop"):
        dirs = glob.glob(os.path.join(root, tag, "p0", sub, mode, "r*"))
        dirs.sort(key=lambda p: float(os.path.basename(p)[1:]))
        for d in dirs:
            if not os.path.exists(os.path.join(d, "softloop.npz")):
                continue
            row = load_one(d)
            row["tag"] = tag
            row["subset"] = sub
            rows.append(row)
    return rows


def best_fit(x, y, families, min_points=5):
    try:
        fs = fit_curve(np.asarray(x, float), np.asarray(y, float),
                       families=families, min_points=min_points)
    except Exception as e:
        return None, str(e)
    if not fs.fits:
        return None, "no fit"
    return fs.fits[0], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=os.path.join(REPO, "results", "looped"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "looped", "analysis"))
    ap.add_argument("--fig-dir", default=os.path.join(REPO, "results", "looped", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    all_rows = []
    by = {}
    for tag, label, sub in MODELS:
        rows = collect_sweep(args.runs_root, tag, sub)
        if tag == "inkling_bf16":
            rows_lh = collect_sweep(args.runs_root, tag, "sweep_lh")
            for r in rows_lh:
                r["subset"] = "sweep_lh"
                r["tag"] = tag
                r["label"] = label
            all_rows.extend(rows_lh)
            by[("inkling_bf16", "sweep_lh")] = rows_lh
        for r in rows:
            r["label"] = label
        all_rows.extend(rows)
        by[(tag, sub)] = rows

    # write calibration_runs.csv
    keys = [k for k in all_rows[0].keys() if k != "dir"]
    with open(os.path.join(args.out_dir, "calibration_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in keys})

    # fits
    fit_rows = []
    fits_sel = {}
    for (tag, sub), rows in by.items():
        label = dict((t, l) for t, l, _ in MODELS).get(tag, tag)
        for mode in ("ar", "loop"):
            rr = sorted([r for r in rows if r["mode"] == mode], key=lambda r: r["r"])
            if len(rr) < 5:
                continue
            x = np.array([r["r"] for r in rr])
            # only use strictly positive x for fits
            pos = x > 0
            xp = x[pos]
            for yname, ylab in (("win_frac", "window divergence fraction"),
                                ("dh0", "median initial response dh0")):
                y = np.array([r[yname] for r in rr])[pos]
                if yname == "win_frac":
                    if np.allclose(y, 1.0) or y.max() <= 0:
                        fit_rows.append(dict(tag=tag, subset=sub, mode=mode, quantity=yname,
                                             best="saturated/empty", formula="", params="",
                                             params_se="", r2="", bic="", n=len(xp),
                                             rc="", r50="", note="y constant"))
                        continue
                    fams = ["hill", "loglogistic0"]
                    # smallest tested r with divergence fraction >= 0.5
                    r50 = ""
                    for rr_ in rr:
                        if rr_["r"] > 0 and rr_["win_frac"] >= 0.5:
                            r50 = rr_["r"]
                            break
                    note = f"r50={r50}"
                else:
                    if y.min() <= 0:
                        fams = ["power+offset", "linear", "exp+offset", "log"]
                    else:
                        fams = ["power+offset", "power", "linear"]
                    note = ""
                f, err = best_fit(xp, y, fams)
                if f is None:
                    fit_rows.append(dict(tag=tag, subset=sub, mode=mode, quantity=yname,
                                         best="FAIL", formula="", params=err or "",
                                         params_se="", r2="", bic="", n=len(xp), rc="", r50="",
                                         note=""))
                    continue
                fits_sel[(tag, sub, mode, yname)] = dict(fit=f, x=xp, y=y, rows=rr)
                line = ";".join(f"{n}={v:.4g}" for n, v in zip(f.pnames, f.params))
                se_line = ";".join(f"{n}_se={v:.3g}" for n, v in zip(f.pnames, f.se))
                extra = note
                rc_val = ""
                if yname == "win_frac" and "k" in f.pnames:
                    rc_val = float(f.params[f.pnames.index("k")])
                    extra += f";rc={rc_val:.4g}"
                    fits_sel[(tag, sub, mode, yname)]["rc"] = rc_val
                # common-form power+offset fit for dh0 (floor + power), for cross-model table
                if yname == "dh0":
                    f2, err2 = best_fit(xp, y, ["power+offset"])
                    if f2 is not None:
                        p2 = ";".join(f"{n}={v:.4g}" for n, v in zip(f2.pnames, f2.params))
                        extra += f";power+offset[{p2}]"
                fit_rows.append(dict(tag=tag, subset=sub, mode=mode, quantity=yname,
                                     best=f.name, formula=f.formula, params=line,
                                     params_se=se_line, r2=round(float(f.r2), 4),
                                     bic=round(float(f.bic), 2), n=len(xp),
                                     rc=rc_val if rc_val != "" else "",
                                     r50=(r50 if yname == "win_frac" else ""), note=extra))

    with open(os.path.join(args.out_dir, "calibration_fits.csv"), "w", newline="") as f:
        keys = sorted(set(k for r in fit_rows for k in r.keys()))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in fit_rows:
            w.writerow(r)

    print(f"{'model':22s} {'mode':4s} {'y':8s} {'best':14s} {'params':42s} {'R2':>7s} note")
    for r in fit_rows:
        print(f"{r['tag']:22s} {r['mode']:4s} {r['quantity']:8s} {r['best']:14s} "
              f"{r['params'][:42]:42s} {str(r['r2']):>7s} {r.get('note','')}")

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 160, "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Fig 1: per-model AR + loop divergence fraction vs r
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0), sharex=False)
    for ax, (tag, label, sub) in zip(axes.ravel(), MODELS):
        for mode, ls, mk in (("ar", "-", "o"), ("loop", "--", "s")):
            rows = sorted([r for r in by[(tag, sub)] if r["mode"] == mode], key=lambda r: r["r"])
            if not rows:
                continue
            x = [r["r"] for r in rows]
            y = [r["win_frac"] for r in rows]
            ax.plot(x, y, ls=ls, marker=mk, ms=4.5, lw=1.4, label=f"{mode.upper()} window-diverged")
            # fitted critical curve for ar
            key = (tag, sub, mode, "win_frac")
            if mode == "ar" and key in fits_sel:
                fs = fits_sel[key]
                xpos = [v for v in x if v > 0]
                xx = np.logspace(np.log10(min(xpos)), np.log10(max(xpos)), 100)
                yy = fs["fit"].predict(xx)
                ax.plot(xx, yy, ls=":", lw=1.1, alpha=0.8)
        if tag == "inkling_bf16":
            rows = sorted([r for r in by[(tag, "sweep_lh")] if r["mode"] == "ar"], key=lambda r: r["r"])
            if rows:
                ax.plot([r["r"] for r in rows], [r["win_frac"] for r in rows],
                        ls="none", marker="^", ms=5, mfc="none", color="#ff7f0e",
                        label="AR (T=300, K=16)")
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(label + (" (FP32)" if "fp32" in tag else " (bf16)"))
        ax.set_xlabel("perturbation radius r (input-embedding L2 norm)")
        ax.set_ylabel("fraction of rows window-diverged")
        ax.legend(loc="lower right", frameon=False)
    fig.suptitle("Calibration: divergence vs radius (criterion: >=25 top-1 flips in a 50-step window)", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "fig_calib_divergence_vs_r.png"))
    plt.close(fig)

    # Fig 2: dh0 vs r (initial response) with fits
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for tag, label, sub in MODELS:
        rows = sorted([r for r in by[(tag, sub)] if r["mode"] == "ar"], key=lambda r: r["r"])
        x = np.array([r["r"] for r in rows]); y = np.array([r["dh0"] for r in rows])
        axes[0].plot(x, y, marker="o", ms=4, lw=1.2, color=COLORS[tag],
                     label=label + (" (FP32)" if "fp32" in tag else " (bf16)"))
        key = (tag, sub, "ar", "dh0")
        if key in fits_sel and tag in ("ouro14_fp32", "ouro26_fp32", "huginn_fp32"):
            fs = fits_sel[key]
            xx = np.logspace(np.log10(max(x.min(), 1e-4)), np.log10(x.max()), 100)
            axes[0].plot(xx, fs["fit"].predict(xx), ls=":", lw=1.0, color=COLORS[tag], alpha=0.8)
        rows = sorted([r for r in by[(tag, sub)] if r["mode"] == "loop"], key=lambda r: r["r"])
        axes[1].plot([r["r"] for r in rows], [r["dh0"] for r in rows], marker="s", ms=4, lw=1.2,
                     color=COLORS[tag], label=label + (" (FP32)" if "fp32" in tag else " (bf16)"))
    for ax, ttl in zip(axes, ("AR (independent token feedback)", "closed loop (soft-embedding feedback)")):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("perturbation radius r")
        ax.set_ylabel("median initial hidden distance dh(t=0)")
        ax.set_title(ttl)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Initial response scales with radius; bf16 models sit on a numerical floor", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "fig_calib_dh0_vs_r.png"))
    plt.close(fig)

    # Fig 3: AR divergence collapse vs r / r_c
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for tag, label, sub in MODELS:
        key = (tag, sub, "ar", "win_frac")
        if tag == "inkling_base_bf16":
            continue
        if key not in fits_sel or "rc" not in fits_sel[key]:
            continue
        fs = fits_sel[key]
        rc = fs["rc"]
        xr = np.array([r["r"] for r in fs["rows"]], float)
        y = np.array([r["win_frac"] for r in fs["rows"]], float)
        m = xr > 0
        x = xr[m] / rc
        y = y[m]
        ax.plot(x, y, marker="o", ms=4.5, lw=1.2, color=COLORS[tag],
                label=f"{label} (r_c={rc:.3g})")
    ax.axvline(1.0, color="k", ls="--", lw=0.9, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"normalised radius $r/r_c$ (r_c = fitted half-divergence radius)")
    ax.set_ylabel("fraction of rows window-diverged")
    ax.set_title("AR divergence thresholds align at r/r_c ~= 1")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "fig_calib_ar_collapse.png"))
    plt.close(fig)

    # Fig 4: latency vs r: AR window-divergence onset; loop first-flip time
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for tag, label, sub in MODELS:
        rows = sorted([r for r in by[(tag, sub)] if r["mode"] == "ar"], key=lambda r: r["r"])
        x = [r["r"] for r in rows if np.isfinite(r["med_tdiv"])]
        y = [r["med_tdiv"] for r in rows if np.isfinite(r["med_tdiv"])]
        if x:
            axes[0].plot(x, y, marker="o", ms=4, lw=1.3, color=COLORS[tag],
                         label=label + (" (FP32)" if "fp32" in tag else " (bf16)"))
        rows = sorted([r for r in by[(tag, sub)] if r["mode"] == "loop"], key=lambda r: r["r"])
        x = [r["r"] for r in rows if np.isfinite(r["med_first"])]
        y = [r["med_first"] for r in rows if np.isfinite(r["med_first"])]
        if x:
            axes[1].plot(x, y, marker="s", ms=4, lw=1.3, color=COLORS[tag],
                         label=label + (" (FP32)" if "fp32" in tag else " (bf16)"))
    axes[0].set_title("AR: median onset of 50-step window divergence")
    axes[1].set_title("closed loop: median first top-1 flip")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("perturbation radius r")
        ax.set_ylabel("steps from prompt")
    axes[0].legend(frameon=False, fontsize=7.2)
    fig.suptitle("Latency of divergence decreases with radius (rows with no event omitted)", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "fig_calib_latency_vs_r.png"))
    plt.close(fig)
    print("figures written to", args.fig_dir)


if __name__ == "__main__":
    main()
