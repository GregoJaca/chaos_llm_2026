"""Rebuild the paper's PDF figures in writing/Chaos_in_LLM/figures/ from the
phase-2 summaries (results/phase2_summary), with enlarged typography and no
median-onset vertical lines.

Run the legacy builder (analysis_update/build_paper_figures.py) first for the
figures whose data live only in the old A1/nonnorm campaigns (depth grid,
time-layers, rotation, 4k window run, thesis wraps); this script overwrites
the long-horizon and closed-loop families with phase-2 data. The
temperature/FSLE/finite-time metrics are built once each, for all 12 models
with percentile bands:

    pack_loop_metric_T_all12_pct.pdf, pack_loop_fsle_all12_pct.pdf,
    pack_loop_finitetime_all12_pct.pdf

plus pack_loop_selfreg_all12.pdf and the two 4-model self-regulation
variants (pack_loop_selfreg_4models_rows.pdf, pack_loop_selfreg_4models_2x2.pdf).

    python analysis_phase2/build_paper_pdfs.py
"""
import os
import sys
from collections import Counter

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis_update"))

from summary import (CANONICAL_MODELS, NAME, TAGS, Summary, apply_pub_style,
                     fit_sat, plt, sat)  # noqa: E402
from pub_style import (LAYER_COLS_3, LAYER_COLS_4, MODEL_COL,  # noqa: E402
                       apply_grid_style, save_pub)

ORIG8 = [m for m in CANONICAL_MODELS
         if m in ("DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
                  "Qwen3.5-9B", "Mamba-130m", "Pythia-410m", "randQwen")]
SAMPLING7 = [m for m in CANONICAL_MODELS
             if m in ("DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
                      "Mamba-130m", "Pythia-410m", "randQwen")]

MODE_STYLE2 = {
    "ar": dict(color="#1f77b4", ls="-", label="independent AR"),
    "loop": dict(color="#d62728", ls="-", label="closed loop"),
    "replay_ar": dict(color="#4d5560", ls="--", label="replay"),
    "replay_loop": dict(color="#4d5560", ls="--", label="matched replay"),
    "crn": dict(color="#2ca02c", ls="--", label="CRN"),
}


def load_filtered():
    """Summary with the 512-direction AR runs excluded (paper protocol K=128)."""
    D = Summary()
    D.metas = {k: v for k, v in D.metas.items()
               if "/k512/" not in v.get("path", "")}
    keep = set(D.metas)
    D.arrs = {k: v for k, v in D.arrs.items()
              if k.rsplit("|", 1)[0] in keep}
    return D


def _temp(kind):
    return 0.0 if kind == "ar" else 1.0


def onset(D, tag, kind, mult=1, prompt=1, long=0, temp=None):
    if temp is None:
        temp = _temp(kind)
    a, _ = D.pooled("onset", model=tag, prompt=prompt, kind=kind, temp=temp,
                    mult=mult, long=long)
    return a


def layer_curve(D, tag, kind, mult=1, prompt=1, long=0, temp=None):
    if temp is None:
        temp = _temp(kind)
    c, ms = D.curve("a_layers", model=tag, prompt=prompt, kind=kind, temp=temp,
                    mult=mult, long=long)
    lay = ms[0].get("layers", []) if ms else []
    return (c[0] if c else None), lay


def a_dir_norm(D, tag, kind, temp=1.0, mult=1, long=0, prompt=1):
    """Pooled per-direction last-layer curves normalised at saved t=1."""
    a, ms = D.pooled("a_dir", model=tag, prompt=prompt, kind=kind, temp=temp,
                     mult=mult, long=long)
    if a is None or len(a) == 0:
        return None, ms
    a = np.asarray(a, float)
    return a / np.maximum(a[:, [0]], 1e-300), ms


TOKENS_SAVED = lambda n: 1 + 8 * np.arange(n)  # noqa: E731 (stride 8, t0=1)


def plain_log_formatter():
    """Log-axis ticks: powers of ten as $10^k$, everything else plain (0.6 not 6e-1)."""
    def fmt(v, pos):
        if v <= 0:
            return ""
        lv = np.log10(v)
        if abs(lv - round(lv)) < 1e-9:
            return f"$10^{{{int(round(lv))}}}$"
        return f"{v:.3g}"
    return FuncFormatter(fmt)


def plain_decimal_formatter():
    return FuncFormatter(lambda v, pos: f"{v:.3g}")


def plain_log_y(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_major_formatter(plain_log_formatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def plain_log_x(ax):
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.xaxis.set_major_formatter(plain_log_formatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _decade_ylim(ax, vals):
    """Limit a log axis to decade bounds with power-of-ten ticks only."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v) & (v > 0)]
    if len(v) == 0:
        return
    lo_e = int(np.floor(np.log10(v.min() * 0.8)))
    hi_e = int(np.ceil(np.log10(v.max() * 1.25)))
    if hi_e - lo_e < 1:
        hi_e = lo_e + 1
    ticks = [10.0 ** e for e in range(lo_e, hi_e + 1)]
    if len(ticks) > 3:
        keep = sorted({0, len(ticks) // 2, len(ticks) - 1})
        ticks = [ticks[i] for i in keep]
    ax.set_ylim(10.0 ** lo_e, 10.0 ** hi_e)
    ax.set_yticks(ticks)
    plain_log_y(ax)
    ax.yaxis.set_minor_formatter(NullFormatter())


def interp_tokens(a_norm):
    """Log-interpolate saved (stride-8) curves onto every token t=1..1593."""
    t_s = TOKENS_SAVED(a_norm.shape[1])
    t_full = np.arange(1, int(t_s[-1]) + 1)
    la = np.log(np.maximum(a_norm, 1e-300))
    out = np.array([np.interp(t_full, t_s, row) for row in la])
    return t_full, np.exp(out)


def _shared_legend(fig, handles, labels, ncol=None, y=1.01, fontsize=16.5):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol or len(labels), frameon=False, fontsize=fontsize,
               columnspacing=1.6, handletextpad=0.6)


def horizon_panel(ax, D, tag, kind, title, show_legend=False):
    A, lay = layer_curve(D, tag, kind)
    if A is None:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#777777")
        ax.set_title(title, loc="left")
        return
    t = np.arange(1, A.shape[1])
    n = A.shape[0]
    cols = LAYER_COLS_4 if n <= 4 else plt.cm.viridis(np.linspace(0.05, 0.95, n))
    for li in range(n):
        ax.loglog(t, np.maximum(A[li, 1:], 1e-12), lw=1.4, color=cols[li],
                  label=rf"$\ell={lay[li]}$" if li < len(lay) else None)
    # NOTE: median-onset dotted vline removed per author request (2026-12-08)
    plain_log_y(ax)
    ax.set_title(title, loc="left")
    if show_legend:
        ax.legend(loc="best", fontsize=16.5)
    ax.grid(alpha=0.25, which="both")


SLOTS = [("ar", "(a) independent AR"), ("tf", "(b) teacher-forced"),
         ("replay_loop", "(c) replay"), ("loop", "(d) closed loop")]


def build_long_horizon(D):
    for name in ["DeepSeek-1.5B", "randQwen", "Qwen3-14B"]:
        tag = TAGS[name]
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.2), sharex=True,
                                 constrained_layout=True)
        for idx, (ax, (kind, lbl)) in enumerate(zip(axes.flat, SLOTS)):
            horizon_panel(ax, D, tag, kind, lbl, show_legend=(idx == 0))
            if idx % 2 == 0:
                ax.set_ylabel(r"$\|\delta h_\ell(t)\|$")
            if idx >= 2:
                ax.set_xlabel(r"$t$")
        save_pub(fig, f"long_horizon_matchedreplay_{tag}")

    for kind, fname in [("ar", "long_horizon_ind_grid"),
                        ("tf", "long_horizon_tf_grid"),
                        ("replay_loop", "long_horizon_replaymatched_grid"),
                        ("loop", "long_horizon_loop_grid")]:
        fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4), sharex=True)
        for ax, name in zip(axes.flat, CANONICAL_MODELS):
            horizon_panel(ax, D, TAGS[name], kind, name)
        handles = [plt.Line2D([0], [0], color=c, lw=2.0) for c in LAYER_COLS_4]
        labels = [r"$\ell \approx L/4$", r"$\ell \approx L/2$",
                  r"$\ell \approx 3L/4$", r"$\ell \approx L$"]
        _shared_legend(fig, handles, labels, ncol=4, y=1.01, fontsize=16.5)
        fig.supxlabel(r"$t$", y=0.01, fontsize=23)
        fig.supylabel(r"$\|\delta h_\ell(t)\|$", x=0.01, fontsize=23)
        fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
        save_pub(fig, fname)

    # ECDF / mode-summary / onset-concentration: removed by the author
    print_stats_div(D)


def print_stats_div(D):
    print("\n== div_p1 (k512 excluded) + loop/TF a_end ratios ==")
    ratios = []
    for name in CANONICAL_MODELS:
        tag = TAGS[name]
        parts = []
        meds = {}
        for kind in ("ar", "loop", "replay_ar", "replay_loop"):
            a = onset(D, tag, kind)
            if a is None:
                parts.append(f"{kind}=NA"); continue
            ok = a[a >= 0]
            med = float(np.median(ok)) if len(ok) else None
            meds[kind] = med
            parts.append(f"{kind}={100*float((a>=0).mean()):.1f}%@{med}(n{len(a)})")
        tfA, _ = layer_curve(D, tag, "tf")
        lpA, _ = layer_curve(D, tag, "loop")
        r = None
        if tfA is not None and lpA is not None:
            r = float(lpA[-1, -1] / tfA[-1, -1])
            ratios.append(r)
        ar_med, lp_med = meds.get("ar"), meds.get("loop")
        onset_ratio = (ar_med / lp_med) if (ar_med and lp_med) else None
        print(f"{name:16s} " + " ".join(parts)
              + f" loop/TF_aend={r} ar/loop_med={onset_ratio}")
    if ratios:
        print(f"loop/TF a_end ratio range: {min(ratios):.1f}--{max(ratios):.1f}")


def ratio_curves(D, tag, mult=1, temp=1.0, prompt=1, long=0):
    """Pooled median/IQR of ln(a_closed/a_replay) over matched pairs."""
    ms = [m for m in D.pairs(label="loop_replay_loop", model=tag, mult=mult,
                            temp=temp, prompt=prompt, long=long, paired=1)
          if D.arr(m, "lr_med") is not None]
    if not ms:
        return None
    banded = [m for m in ms
              if D.arr(m, "lr_hi") is not None
              and np.isfinite(D.arr(m, "lr_hi")).any()]
    use = banded or ms
    step = min(int(m.get("stride", 1)) for m in use)
    tmax = max(int(m.get("t0", 0)) + (len(D.arr(m, "lr_med")) - 1)
               * int(m.get("stride", 1)) for m in use)
    grid = np.arange(1, tmax + 1, step)

    def interp(m, field):
        v = D.arr(m, field)
        if v is None:
            return None
        tv = int(m.get("t0", 0)) + np.arange(len(v)) * int(m.get("stride", 1))
        ok = np.isfinite(v)
        if ok.sum() < 2:
            return None
        return np.interp(grid, tv[ok], np.asarray(v, float)[ok],
                         left=np.nan, right=np.nan)

    def pool(field, pool_ms):
        A = np.array([x for x in (interp(m, field) for m in pool_ms)
                      if x is not None])
        if A.size == 0:
            return np.full(len(grid), np.nan)
        with np.errstate(all="ignore"):
            return np.nanmedian(A, 0)

    n_dirs = int(np.nansum([m.get("n_dirs", 0) for m in ms]))
    return grid, pool("lr_med", ms), pool("lr_lo", banded), pool("lr_hi", banded), n_dirs


def build_loop_loglog(D, tag, display, fname):
    rc = ratio_curves(D, tag, long=3000)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    ax = axes[0]
    for kind, key in (("loop", "loop"), ("replay_loop", "replay_loop")):
        an, _ = a_dir_norm(D, tag, kind, long=3000)
        if an is None:
            continue
        t = TOKENS_SAVED(an.shape[1])
        med = np.median(an, axis=0)
        lo, hi = np.percentile(an, [25, 75], axis=0)
        st = MODE_STYLE2[key]
        ax.fill_between(t, np.maximum(lo, 1e-8), hi, color=st["color"],
                        alpha=0.14, lw=0)
        ax.plot(t, med, color=st["color"], ls="-" if key == "loop" else "--",
                lw=1.7, label=st["label"])
        print(f"{tag} long3000 {kind}: n={an.shape[0]} end_med={med[-1]:.2f} "
              f"range_med=({med.min():.2f},{med.max():.2f})")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    plain_log_y(ax)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$")
    ax.set_title(f"(a) {display}", loc="left")
    ax.legend(loc="upper left")
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    if rc is not None:
        t, med, lo, hi, n_dirs = rc
        ax.fill_between(t, np.exp(np.maximum(lo, -20)), np.exp(hi),
                        color="#2ca02c", alpha=0.15, lw=0)
        ax.plot(t, np.exp(med), color="#2ca02c", lw=1.5, label="median ratio")
        L, tau, r2 = fit_sat(t, med)
        tt = np.linspace(max(t[0], 1), t[-1], 400)
        ax.plot(tt, np.exp(sat(tt, L, tau)), "k--", lw=1.5,
                label="saturating fit")
        t90 = t[np.argmax(med >= 0.9 * med[-1])] if np.isfinite(med[-1]) else None
        print(f"{tag} long3000 ratio: n_dirs={n_dirs} fit L={L:.2f} tau={tau:.0f} "
              f"R2={r2:.2f} end_ln={med[-1]:.2f} t90={t90}")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_yscale("log")
    plain_log_y(ax)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$")
    ax.set_title("(b)", loc="left")
    ax.legend(loc="lower right", fontsize=16.5)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout(w_pad=2.0)
    save_pub(fig, fname)


def build_ratio_grids(D):
    ratio_data = {}
    for name in CANONICAL_MODELS:
        rc = ratio_curves(D, TAGS[name])
        if rc is None:
            print(f"ratio MISSING pairs: {name}")
            continue
        t, med, lo, hi, n_dirs = rc
        L, tau, r2 = fit_sat(t, med)
        ratio_data[name] = dict(t=t, med=med, lo=lo, hi=hi, L=L, tau=tau,
                                r2=r2, n_dirs=n_dirs)
        print(f"ratio {name:16s} n_dirs={n_dirs} tmax={t[-1]} "
              f"L={L:.2f} tau={tau:.0f} R2={r2:.2f} end_ln={med[-1]:.2f}")
    for logy, fname in ((True, "pack_loop_ratio_per_model_linlog"),):
        fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4))
        for ax, name in zip(axes.flat, CANONICAL_MODELS):
            d = ratio_data.get(name)
            if d is None:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="#777777")
                ax.set_title(name)
                continue
            t, med, lo, hi = d["t"], d["med"], d["lo"], d["hi"]
            if logy:
                lo_p = np.exp(np.maximum(lo, -20)); med_p = np.exp(med)
                hi_p = np.exp(hi)
            else:
                lo_p, med_p, hi_p = np.exp(lo), np.exp(med), np.exp(hi)
            c = MODEL_COL[name]
            ax.fill_between(t, lo_p, hi_p, color=c, alpha=0.18, lw=0)
            ax.plot(t, med_p, color=c, lw=1.6)
            step = max(1, len(t) // 60)
            ax.plot(t[::step], med_p[::step], "o", color=c, ms=3.0)
            if np.isfinite(d["L"]):
                tt = np.linspace(max(t[0], 1), t[-1], 300)
                ax.plot(tt, np.exp(sat(tt, d["L"], d["tau"])), "k--", lw=1.3)
            ax.axhline(1.0, color="k", ls=":", lw=0.8)
            if logy:
                ax.set_yscale("log")
                plain_log_y(ax)
            ax.set_title(name)
            ax.grid(True, which="both", alpha=0.25)
        handles = [plt.Line2D([0], [0], color="#444444", lw=2.0),
                   plt.Line2D([0], [0], color="k", ls="--", lw=1.6)]
        _shared_legend(fig, handles, ["median (IQR)", "saturating fit"],
                       ncol=2, y=1.01, fontsize=16.5)
        fig.supxlabel(r"$t$", y=0.01, fontsize=23)
        fig.supylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$", x=0.01, fontsize=23)
        fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
        save_pub(fig, fname)


def M_per_dir(a_norm):
    return np.mean(np.log(np.maximum(a_norm, 1e-300)), axis=1)


def build_metric_M(D, error=False):
    labels, series, los, his, ns = [], [], [], [], []
    print("\n== M (phase2, 1600 steps, median over dirs) ==")
    for name in CANONICAL_MODELS:
        row, lorow, hirow, nrow = [], [], [], []
        for kind, temp in (("loop", 1.0), ("crn", 1.0), ("replay_loop", 1.0)):
            an, _ = a_dir_norm(D, TAGS[name], kind, temp=temp)
            if an is None:
                row.append(np.nan); lorow.append(np.nan); hirow.append(np.nan)
                nrow.append(0)
            else:
                Md = M_per_dir(an)
                row.append(float(np.median(Md)))
                lorow.append(float(np.percentile(Md, 25)))
                hirow.append(float(np.percentile(Md, 75)))
                nrow.append(int(len(Md)))
        labels.append(name); series.append(row); los.append(lorow)
        his.append(hirow); ns.append(nrow)
        print(f"{name:16s} loop={row[0]:.2f} crn={row[1]:.2f} "
              f"replay={row[2]:.2f} n={nrow}")
    series = np.array(series, float)
    los = np.array(los, float); his = np.array(his, float)
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    x = np.arange(len(labels))
    for j, key in enumerate(("loop", "crn", "replay_loop")):
        st = MODE_STYLE2[key]
        kw = {}
        if error:
            yerr = np.vstack([series[:, j] - los[:, j], his[:, j] - series[:, j]])
            yerr = np.where(np.isfinite(yerr), yerr, 0.0)
            kw = dict(yerr=yerr, capsize=3.0,
                      error_kw=dict(ecolor="#333333", elinewidth=1.1))
        ax.bar(x + (j - 1) * 0.26, series[:, j], width=0.25,
               color=st["color"], label=st["label"], **kw)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel(r"$M = \langle \log a_t \rangle_t$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save_pub(fig, "pack_loop_metric_M_error" if error else "pack_loop_metric_M")


def _last_layer_grid(D, kind, fname, use_mean=True):
    """Last-layer-only companion to the horizon grids: mean (or, for TF,
    median) of a_t over pooled directions with IQR band, same layout."""
    temp = 0.0 if kind == "ar" else 1.0
    col = LAYER_COLS_4[-1]
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4), sharex=True)
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        if use_mean:
            an, _ = a_dir_norm(D, TAGS[name], kind, temp=temp)
            if an is None:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="#777777")
                ax.set_title(name, loc="left")
                continue
            t = TOKENS_SAVED(an.shape[1])
            cen = np.mean(an, axis=0)
            lo, hi = np.percentile(an, [25, 75], axis=0)
            print(f"lastlayer {kind:10s} {name:16s} mean n_dirs={len(an)}")
        else:
            # TF summaries store a_med/a_lo/a_hi per run (no a_dir): use the
            # stored median/IQR bands directly, median-pooled over runs.
            ms = [m for m in D.runs(model=TAGS[name], prompt=1, kind=kind,
                                    temp=temp, mult=1, long=0)
                  if D.arr(m, "a_med") is not None]
            if not ms:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="#777777")
                ax.set_title(name, loc="left")
                continue
            def _stack(field):
                A = [np.asarray(D.arr(m, field), float) for m in ms]
                T = min(len(a) for a in A)
                return np.median(np.stack([a[:T] for a in A]), axis=0)
            cen = _stack("a_med"); lo = _stack("a_lo"); hi = _stack("a_hi")
            t = np.arange(1, len(cen) + 1)
            print(f"lastlayer {kind:10s} {name:16s} median runs={len(ms)} "
                  f"K={[m.get('K') for m in ms]}")
        ax.fill_between(t, np.maximum(lo, 1e-8), np.maximum(hi, 1e-8),
                        color=col, alpha=0.18, lw=0)
        ax.loglog(t, np.maximum(cen, 1e-12), lw=1.4, color=col)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        plain_log_y(ax)
        ax.set_title(name, loc="left")
        ax.grid(alpha=0.25, which="both")
    fig.supxlabel(r"$t$", y=0.01, fontsize=23)
    fig.supylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$", x=0.01, fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 1.0), h_pad=0.5, w_pad=0.5)
    save_pub(fig, fname)


def build_last_layer_grids(D):
    _last_layer_grid(D, "ar", "long_horizon_ind_lastlayer_mean", use_mean=True)
    _last_layer_grid(D, "tf", "long_horizon_tf_lastlayer_med", use_mean=False)
    _last_layer_grid(D, "replay_loop", "long_horizon_replaymatched_lastlayer_mean",
                     use_mean=True)
    _last_layer_grid(D, "loop", "long_horizon_loop_lastlayer_mean",
                     use_mean=True)


def build_metric_T(D, pct=False):
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.4), sharex=True)
    print("\n== metric_T" + (" pct" if pct else "") + " ==")
    for ax, n in zip(axes.flat, CANONICAL_MODELS):
        for kind, mk, ls in (("loop", "o", "-"), ("replay_loop", "s", "--")):
            Ts, meds, los, his = [], [], [], []
            for T in (0.35, 0.5, 1.0, 2.0):
                an, _ = a_dir_norm(D, TAGS[n], kind, temp=T)
                if an is None:
                    continue
                Md = M_per_dir(an)
                Ts.append(T); meds.append(float(np.median(Md)))
                los.append(float(np.percentile(Md, 25)))
                his.append(float(np.percentile(Md, 75)))
            if not Ts:
                continue
            st = MODE_STYLE2[kind if kind == "loop" else "replay_ar"]
            col = "#d62728" if kind == "loop" else "#4d5560"
            ax.plot(Ts, meds, mk + ls, color=col, ms=4.5, lw=1.7)
            if pct:
                yerr = [np.array(meds) - np.array(los), np.array(his) - np.array(meds)]
                ax.errorbar(Ts, meds, yerr=yerr, color=col, ecolor=col,
                            elinewidth=1.2, capsize=3, fmt="none")
            print(f"{n:16s} {kind:12s} " + " ".join(
                f"T{T}={v:.2f}" for T, v in zip(Ts, meds)))
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.35, 0.5, 1.0, 2.0])
        ax.set_xticklabels(["0.35", "0.5", "1", "2"], rotation=25, ha="right")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(n)
        ax.grid(True, which="both", alpha=0.25)
    handles = [plt.Line2D([0], [0], color="#d62728", marker="o", ls="-", lw=1.8),
               plt.Line2D([0], [0], color="#4d5560", marker="s", ls="--", lw=1.8)]
    _shared_legend(fig, handles, ["closed loop", "matched replay"],
                   ncol=2, y=1.01, fontsize=16.5)
    fig.supxlabel(r"temperature $T$", y=0.01, fontsize=23)
    fig.supylabel(r"$M$", x=0.01, fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    save_pub(fig, "pack_loop_metric_T_all12_pct")


S_LEVELS = np.array([2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
TAUS = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120])


def fsle_per_dir(a_full):
    """t_S per direction on the full token grid; returns rate matrix [K, len(S)]."""
    K = a_full.shape[0]
    rates = np.full((K, len(S_LEVELS)), np.nan)
    for j, sv in enumerate(S_LEVELS):
        hit = a_full > sv
        idx = np.argmax(hit, axis=1)
        ok = hit.any(axis=1)
        t_s = idx[ok] + 1  # tokens (grid starts at t=1)
        rates[ok, j] = np.log(sv) / np.maximum(t_s, 1)
    return rates


def build_fsle(D, models, pct=False, suffix=""):
    nrow = 3 if len(models) > 8 else 2
    ncol = 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.6, 6.4 if nrow == 2 else 8.4))
    for ax, n in zip(axes.flat, models):
        for kind, col, mk in (("loop", "#d62728", "o"), ("replay_loop", "#4d5560", "o")):
            an, _ = a_dir_norm(D, TAGS[n], kind, temp=1.0)
            if an is None:
                print(f"fsle MISSING {n} {kind}")
                continue
            _, af = interp_tokens(an)
            rates = fsle_per_dir(af)
            if pct:
                med = np.nanmedian(rates, axis=0)
                lo = np.nanpercentile(rates, 25, axis=0)
                hi = np.nanpercentile(rates, 75, axis=0)
                ok = np.isfinite(med)
                ax.fill_between(np.log(S_LEVELS[ok]), lo[ok], hi[ok],
                                color=col, alpha=0.15, lw=0)
                ax.plot(np.log(S_LEVELS[ok]), med[ok], ls="-" if kind == "loop" else "--",
                        color=col, lw=1.6)
                ax.plot(np.log(S_LEVELS[ok]), med[ok], "o", color=col, ms=3.5)
            else:
                frac = np.isfinite(rates).mean(axis=0)
                med_t = np.full(len(S_LEVELS), np.nan)
                for j in range(len(S_LEVELS)):
                    r = rates[:, j]
                    ok = np.isfinite(r)
                    if ok.any():
                        t_s = np.log(S_LEVELS[j]) / r[ok]
                        med_t[j] = np.log(S_LEVELS[j]) / np.median(t_s)
                ok = np.isfinite(med_t) & (med_t > 0)
                if not ok.any():
                    continue
                rr = med_t[ok]
                ax.plot(np.log(S_LEVELS[ok]), rr,
                        ls="-" if kind == "loop" else "--", color=col, lw=1.6)
                solid = frac[ok] >= 0.3
                ax.plot(np.log(S_LEVELS[ok][solid]), rr[solid], "o",
                        color=col, ms=4.8)
                ax.plot(np.log(S_LEVELS[ok][~solid]), rr[~solid], "o",
                        mfc="white", mec=col, mew=1.4, ms=5.0)
        ax.set_title(n)
        ax.grid(alpha=0.25)
    for j in range(len(models), nrow * ncol):
        axes.flat[j].axis("off")
    handles = [plt.Line2D([0], [0], color="#d62728", marker="o", ls="-", lw=1.8),
               plt.Line2D([0], [0], color="#4d5560", marker="o", ls="--", lw=1.8)]
    _shared_legend(fig, handles, ["closed loop", "matched replay"],
                   ncol=2, y=1.01, fontsize=16.5)
    fig.supxlabel(r"$\log S$", y=0.01, fontsize=23)
    fig.supylabel(r"$\log S / t_S$ (nats/step)", x=0.01, fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    save_pub(fig, f"pack_loop_fsle{suffix}" + ("_pct" if pct else ""))


def lambda_per_dir(af, taus=TAUS):
    la = np.log(np.maximum(af, 1e-300))
    out = np.full((af.shape[0], len(taus)), np.nan)
    for j, tau in enumerate(taus):
        if af.shape[1] <= tau:
            continue
        out[:, j] = np.mean(la[:, tau:] - la[:, :-tau], axis=1) / tau
    return out


def build_finitetime(D, models, pct=False, suffix=""):
    nrow = 3 if len(models) > 8 else 2
    fig, axes = plt.subplots(nrow, 4, figsize=(11.6, 6.4 if nrow == 2 else 8.4),
                             sharex=True)
    for ax, n in zip(axes.flat, models):
        for kind, col, mk in (("loop", "#d62728", "o"), ("replay_loop", "#4d5560", "s")):
            an, _ = a_dir_norm(D, TAGS[n], kind, temp=1.0)
            if an is None:
                print(f"finitetime MISSING {n} {kind}")
                continue
            _, af = interp_tokens(an)
            lam = lambda_per_dir(af)
            med = np.nanmedian(lam, axis=0)
            if pct:
                lo = np.nanpercentile(lam, 25, axis=0)
                hi = np.nanpercentile(lam, 75, axis=0)
                ax.fill_between(TAUS, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(TAUS, med, marker=mk, ls="-" if kind == "loop" else "--",
                    color=col, ms=4.2, lw=1.6)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(plain_decimal_formatter())
        ax.set_title(n)
        ax.grid(True, which="both", alpha=0.25)
    for j in range(len(models), nrow * 4):
        axes.flat[j].axis("off")
    handles = [plt.Line2D([0], [0], color="#d62728", marker="o", ls="-", lw=1.8),
               plt.Line2D([0], [0], color="#4d5560", marker="s", ls="--", lw=1.8)]
    _shared_legend(fig, handles, ["closed loop", "matched replay"],
                   ncol=2, y=1.01, fontsize=16.5)
    fig.supxlabel(r"lag $\tau$", y=0.01, fontsize=23)
    fig.supylabel(r"$\Lambda(\tau)$", x=0.01, fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    save_pub(fig, f"pack_loop_finitetime{suffix}" + ("_pct" if pct else ""))


def build_sampling_modes(D, models, fname):
    nrow = 3 if len(models) > 8 else 2
    fig, axes = plt.subplots(nrow, 4, figsize=(11.6, 6.4 if nrow == 2 else 8.4),
                             sharex=True)
    for ax, name in zip(axes.flat, models):
        for kind, ls in (("loop", "-"), ("crn", "--"), ("replay_loop", ":")):
            an, _ = a_dir_norm(D, TAGS[name], kind, temp=1.0)
            if an is None:
                print(f"sampling MISSING {name} {kind}")
                continue
            t = TOKENS_SAVED(an.shape[1])
            sel = t <= 601
            med = np.median(an, axis=0)
            lo, hi = np.percentile(an, [25, 75], axis=0)
            c = MODE_STYLE2[kind]["color"]
            ax.fill_between(t[sel], np.maximum(lo[sel], 1e-8), hi[sel],
                            color=c, alpha=0.11, lw=0)
            ax.plot(t[sel], med[sel], color=c, ls=ls, lw=1.6)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        plain_log_y(ax)
        plain_log_x(ax)
        ax.set_xlim(1, 600)
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.25)
    for j in range(len(models), nrow * 4):
        axes.flat[j].axis("off")
    handles = [plt.Line2D([0], [0], color=MODE_STYLE2[k]["color"], ls=ls, lw=2.2)
               for k, ls in (("loop", "-"), ("crn", "--"), ("replay_loop", ":"))]
    _shared_legend(fig, handles, ["closed loop", "CRN", "matched replay"],
                   ncol=3, y=1.01, fontsize=16.5)
    fig.supxlabel(r"$t$", y=0.01, fontsize=23)
    fig.supylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$", x=0.01, fontsize=23)
    fig.tight_layout(rect=(0.025, 0.04, 1.0, 0.92), h_pad=0.5, w_pad=0.5)
    save_pub(fig, fname)


def _roll(x, w=21):
    if len(x) <= w:
        return x
    p = w // 2
    return np.convolve(np.pad(x, p, mode="edge"), np.ones(w) / w, mode="valid")


def _selfreg_panel(ax, D, n, logx, xlabel=False,
                   show_left_ylabel=True, show_right_ylabel=True):
    tag = TAGS[n]
    c, _ = D.curve("a_med", model=tag, prompt=1, kind="loop", temp=1.0,
                   mult=1, long=0)
    cm, _ = D.curve("m_ref", model=tag, prompt=1, kind="loop", temp=1.0,
                    mult=1, long=0)
    if not c or not cm:
        print(f"selfreg MISSING {n}")
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#777777")
        ax.set_title(n, loc="left")
        return
    a_med = c[0]
    m_ref = cm[0]
    t_end = min(len(a_med), len(m_ref))
    t = np.arange(1, t_end + 1)
    a = a_med[:t_end]
    mm = _roll(np.asarray(m_ref[:t_end], float), 21)
    ax.plot(t, np.maximum(a, 1e-6), color="#d62728", lw=1.5)
    if logx:
        ax.set_xscale("log")
    ax.set_xlim(1, t_end)
    ax.set_yscale("log")
    _decade_ylim(ax, np.maximum(a, 1e-6))
    if show_left_ylabel:
        ax.set_ylabel(r"$a_t$", color="#d62728")
    ax.tick_params(axis="y", colors="#d62728")
    ax.grid(True, which="both", alpha=0.2)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.plot(t, mm, color="#1f77b4", lw=1.2)
    ax2.axhline(1.0, color="k", ls=":", lw=0.8)
    ax2.set_yscale("log")
    _decade_ylim(ax2, mm)
    if show_right_ylabel:
        ax2.set_ylabel(r"$m_t / T$", color="#1f77b4")
    ax2.tick_params(axis="y", colors="#1f77b4")
    frac = float(np.mean(np.asarray(m_ref[:t_end], float) < 1.0))
    print(f"selfreg {n:16s} len={t_end} frac_m<1={frac:.3f}")
    ax.set_title(rf"{n}  ($m_t / T < 1$: {100*frac:.0f}%)", loc="left")
    if xlabel:
        ax.set_xlabel(r"$t$")


def build_selfreg(D, models, fname, logx=True, layout="rows", row_height=2.3):
    # Two-column layouts keep y-axis labels only on the outer edges
    # ($a_t$ left of the left column, $m_t / T$ right of the right column);
    # inner tick labels remain, so the column gap stays small.
    if layout in ("2x2", "2col"):
        nrow = 2 if layout == "2x2" else (len(models) + 1) // 2
        fsize = (10.8, 8.8) if layout == "2x2" else (11.6, 2.3 * nrow + 0.5)
        fig, axes = plt.subplots(nrow, 2, figsize=fsize)
        for idx, (ax, n) in enumerate(zip(axes.flat, models)):
            col = idx % 2
            _selfreg_panel(ax, D, n, logx, xlabel=idx >= 2 * (nrow - 1),
                           show_left_ylabel=(col == 0),
                           show_right_ylabel=(col == 1))
    else:
        fig, axes = plt.subplots(len(models), 1,
                                 figsize=(8.8, row_height * len(models) + 0.5),
                                 sharex=False)
        axes = np.atleast_1d(axes)
        for idx, (ax, n) in enumerate(zip(axes, models)):
            _selfreg_panel(ax, D, n, logx, xlabel=(idx == len(models) - 1))
    handles = [plt.Line2D([0], [0], color="#d62728", lw=2.0),
               plt.Line2D([0], [0], color="#1f77b4", lw=1.8)]
    _shared_legend(fig, handles, [r"response $a_t$", r"logit margin $m_t / T$"],
                   ncol=2, y=1.01, fontsize=15.0)
    if layout in ("2x2", "2col"):
        fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.0, w_pad=1.0)
    else:
        fig.tight_layout(rect=(0, 0, 1, 0.985 if len(models) > 2 else 0.94))
    save_pub(fig, fname)



def write_long_horizon_table(D):
    rows = []
    print("\n== long_horizon_table regeneration ==")
    for name in CANONICAL_MODELS:
        tag = TAGS[name]
        ms = D.runs(model=tag, prompt=1, kind="ar", temp=0.0, mult=1, long=0)
        r = float(ms[0]["r"]) if ms else float("nan")
        def divmed(kind):
            a = onset(D, tag, kind)
            if a is None or len(a) == 0:
                return float("nan"), float("nan")
            ok = a[a >= 0]
            return float((a >= 0).mean() * 100), (float(np.median(ok)) if len(ok) else float("nan"))
        ar_p, ar_t = divmed("ar")
        lp_p, lp_t = divmed("loop")
        rp_p, _ = divmed("replay_loop")
        # Normalized TF end response a_L(1600)/a_L(1) from stored a_med
        # bands (raw ||dh_L(1600)|| is not comparable across models: r spans
        # 0.005--6; that mixed-unit column made Mamba (r=6) look like an
        # outlier at 6.09 while its normalized response decays to 0.21).
        _ms = [m for m in D.runs(model=tag, prompt=1, kind="tf", temp=1.0,
                                 mult=1, long=0)
               if D.arr(m, "a_med") is not None]
        a1600 = (float(np.median([float(np.asarray(D.arr(m, "a_med"))[-1])
                                  for m in _ms]))
                 if _ms else float("nan"))
        rows.append((name, r, ar_p, ar_t, lp_p, lp_t, rp_p, a1600))
        print(f"{name:16s} r={r:g} AR {ar_p:.0f}%@{ar_t:.0f} LOOP {lp_p:.0f}%@{lp_t:.0f} "
              f"REPLAY {rp_p:.0f}% TFa={a1600:.2f}")
    lines = [r"\begin{tabular}{l r r r r r r r r}",
             r"\toprule",
             r" & & \multicolumn{2}{c}{independent AR} & \multicolumn{2}{c}{closed loop} & replay & teacher forced \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"model & $r$ & div.\ (\%) & median $t$ & div.\ (\%) & median $t$ & div.\ (\%) & $a(1600)/a(1)$ \\",
             r"\midrule"]
    for (name, r, ar_p, ar_t, lp_p, lp_t, rp_p, a1600) in rows:
        lines.append(f"{name} & {r:g} & {ar_p:.0f} & {ar_t:.0f} & {lp_p:.0f} & {lp_t:.0f} & {rp_p:.0f} & {a1600:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    text = "\n".join(lines)
    for rel in ["writing/final_figures/long_horizon_table_matched.tex",
                "writing/Chaos_in_LLM/final_figures/long_horizon_table_matched.tex",
                "writing/Chaos_in_LLM/final_figures2/long_horizon_table_matched.tex"]:
        p = os.path.join(HERE, rel)
        old = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
        print(rel, "identical_to_current:", old == text)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return text


def main():
    D = load_filtered()
    print("loaded", len(D.metas), "entries (k512 excluded)")
    # Grid figures first, at the larger grid typography.
    apply_pub_style()
    apply_grid_style()
    build_long_horizon(D)
    build_ratio_grids(D)
    build_metric_M(D)
    build_metric_M(D, error=True)
    build_last_layer_grids(D)
    build_metric_T(D, pct=True)
    build_fsle(D, CANONICAL_MODELS, pct=True, suffix="_all12")
    build_finitetime(D, CANONICAL_MODELS, pct=True, suffix="_all12")
    build_sampling_modes(D, CANONICAL_MODELS, "pack_loop_sampling_modes_t600_loglog")
    # Reference-size figures (loglog, self-regulation) at the base style.
    apply_pub_style()
    build_loop_loglog(D, "ds15", "DeepSeek-1.5B", "pack_loop_loglog_ds15")
    build_loop_loglog(D, "randqwen", "randQwen", "pack_loop_loglog_randqwen")
    build_selfreg(D, ORIG8, "pack_loop_selfreg", logx=True)
    build_selfreg(D, ["DeepSeek-14B", "Qwen3-14B"], "pack_loop_selfreg_big",
                  logx=False)
    build_selfreg(D, CANONICAL_MODELS, "pack_loop_selfreg_all12", logx=True)
    four = ["DeepSeek-1.5B", "Qwen3.5-9B", "Mamba-130m", "randQwen"]
    build_selfreg(D, four, "pack_loop_selfreg_4models_rows", logx=True,
                  row_height=3.4)
    build_selfreg(D, four, "pack_loop_selfreg_4models_2x2", logx=True,
                  layout="2x2")
    build_selfreg(D, ORIG8, "pack_loop_selfreg_2col", logx=True,
                  layout="2col")
    write_long_horizon_table(D)
    print("\ndone")


if __name__ == "__main__":
    main()
