"""Regenerate all figures used in writing/Chaos_in_LLM/main.tex as publication-grade PDFs.

Outputs vector PDFs directly to writing/Chaos_in_LLM/figures/ and PNG previews
to _tmp/fig_preview/ for visual verification. Reads exclusively from measured
arrays in results/ and results_big_small/.
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from PIL import Image
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import BIG, HERE, SMALL, a1, big, ecdf, load, soft_runs
from horizon import div_stats, load_ar, load_loop, load_tf, summary
from looputil import TAGS, gather
from pub_style import (
    CANONICAL_MODELS,
    CONTROLS,
    LAYER_COLS_3,
    LAYER_COLS_4,
    MODEL_COL,
    MODE_STYLE,
    PAPER_FIGDIR,
    apply_pub_style,
    plt,
    save_pub,
)

apply_pub_style()


def _shared_legend(fig, handles, labels, ncol=None, y=1.01):
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol or len(labels),
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.6,
    )


def _plain_log_formatter():
    """Log-axis ticks: powers of ten as $10^k$, everything else plain (0.6 not 6e-1)."""
    def fmt(v, pos):
        if v <= 0:
            return ""
        lv = np.log10(v)
        if abs(lv - round(lv)) < 1e-9:
            return f"$10^{{{int(round(lv))}}}$"
        return f"{v:.3g}"
    return FuncFormatter(fmt)


def _plain_log_y(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_major_formatter(_plain_log_formatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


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
    _plain_log_y(ax)
    ax.yaxis.set_minor_formatter(NullFormatter())


def _pick4(dh, layers):
    idx = [i for i, l in enumerate(layers) if l > 0] or list(range(len(layers)))
    if len(idx) > 4:
        idx = [idx[i] for i in np.linspace(0, len(idx) - 1, 4, dtype=int)]
    return dh[:, idx, :], [layers[i] for i in idx]


# -----------------------------------------------------------------------------
# 1. pack_rotation_controls
# -----------------------------------------------------------------------------
def build_rotation_controls():
    files = {
        "DeepSeek-1.5B": "results/nonnorm_w100_big/nonnorm.npz",
        "DeepSeek-14B": "results_big_small/results_big/ds14/nonnorm_w100/nonnorm.npz",
        "Qwen3-14B": "results_big_small/results_big/qwen314/nonnorm_w0/nonnorm.npz",
        "Phi-4": "results_big_small/results_big/phi4/nonnorm_w0/nonnorm.npz",
        "randQwen": "results/update/nonnorm_randqwen3/nonnorm.npz",
    }
    models = [m for m in CANONICAL_MODELS if m in files]
    data = []
    for m in models:
        z = np.load(os.path.join(HERE, files[m]), allow_pickle=True)
        a = z["angles"].astype(float)
        data.append(a[np.isfinite(a)])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))

    ax = axes[0]
    bp = ax.violinplot(data, showextrema=False, widths=0.82)
    for m, body in zip(models, bp["bodies"]):
        body.set_facecolor(MODEL_COL[m])
        body.set_alpha(0.55)
    for i, (m, a) in enumerate(zip(models, data)):
        med = np.median(a)
        lo, hi = np.percentile(a, [25, 75])
        ax.plot([i + 1, i + 1], [lo, hi], color="k", lw=1.4)
        ax.plot(i + 1, med, "o", color="white", mec=MODEL_COL[m], mew=2.0, ms=6.5)
    ax.axhline(90, color="k", ls="--", lw=1.0)
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels(models, rotation=22, ha="right")
    ax.set_ylabel("principal angle (deg)")
    ax.set_title("(a)", loc="left")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for m, a in zip(models, data):
        x, F = ecdf(a)
        ax.plot(x, F, color=MODEL_COL[m], lw=1.9, label=m)
    ax.axvline(90, color="k", ls="--", lw=1.0)
    ax.set_xlim(50, 95)
    ax.set_xlabel("rotation angle (deg)")
    ax.set_ylabel("cumulative fraction")
    ax.set_title("(b)", loc="left")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    fig.tight_layout(w_pad=2.0)
    save_pub(fig, "pack_rotation_controls")


# -----------------------------------------------------------------------------
# 2. pack_depth_relative_grid
# -----------------------------------------------------------------------------
def _load_depth_a1(n, r=0.1):
    ctrl = {
        "Mamba-130m": "results_big_small/ctrl_Mamba_130m.npz",
        "Pythia-410m": "results_big_small/ctrl_Pythia_410m.npz",
        "randQwen": "results_big_small/ctrl_randQwen.npz",
    }
    if n in SMALL:
        z = a1(n)
        ri = int(np.argmin(np.abs(z["radii"] - r)))
        dh = z["dh"][ri].astype(float)
        hn = z["hn"].astype(float)
        rel = dh / np.maximum(hn, 1e-30)[None]
        rmed = np.median(rel, axis=0)
        rlo, rhi = np.percentile(rel, [25, 75], axis=0)
        lay = z["layers"].astype(float)
    elif n in BIG:
        z = big(n)
        med = z["dh_med"].astype(float)
        lo = z["dh_lo"].astype(float)
        hi = z["dh_hi"].astype(float)
        hn = z["norm_h0"].astype(float)
        rmed = med / np.maximum(hn, 1e-30)
        rlo = lo / np.maximum(hn, 1e-30)
        rhi = hi / np.maximum(hn, 1e-30)
        lay = z["layers"].astype(float)
    elif n in ctrl:
        z = load(ctrl[n])
        ri = int(np.argmin(np.abs(z["radii"] - r)))
        med = z["dh_med"][ri].astype(float)
        lo = z["dh_lo"][ri].astype(float)
        hi = z["dh_hi"][ri].astype(float)
        hn = z["norm_h0"].astype(float)
        rmed = med / np.maximum(hn, 1e-30)
        rlo = lo / np.maximum(hn, 1e-30)
        rhi = hi / np.maximum(hn, 1e-30)
        lay = z["layers"].astype(float)
    else:
        return None
    return dict(R=rmed, Rlo=rlo, Rhi=rhi, lay=lay, T=rmed.shape[-1])


def build_depth_relative_grid():
    models = [m for m in CANONICAL_MODELS if m != "Qwen3.5-9B"]
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.6))
    for i, (ax, m) in enumerate(zip(axes.flat, models)):
        d = _load_depth_a1(m)
        if d is None:
            ax.axis("off")
            continue
        t = min(50, d["T"] - 1)
        Rn, Rlo, Rhi = d["R"][:, t], d["Rlo"][:, t], d["Rhi"][:, t]
        x = (d["lay"] - d["lay"][0]) / (d["lay"][-1] - d["lay"][0])
        c = MODEL_COL[m]
        ax.plot(x[1:], Rn[1:] / Rn[1], "o-", ms=3.0, lw=1.7, color=c)
        ax.fill_between(x[1:], Rlo[1:] / Rn[1], Rhi[1:] / Rn[1], color=c, alpha=0.18, lw=0)
        ax.axhline(1.0, color="k", ls=":", lw=0.9)
        ax.set_yscale("log")
        _plain_log_y(ax)
        ax.set_title(m)
        ax.grid(True, which="both", alpha=0.25)
    for j in range(len(models), 12):
        axes.flat[j].axis("off")
    fig.supxlabel(r"normalized depth $\ell / (L - 1)$", y=0.04)
    fig.supylabel(r"$R_\ell / R_1$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.09, 1.0, 1.0))
    save_pub(fig, "pack_depth_relative_grid")


# -----------------------------------------------------------------------------
# 3. Long-horizon AR figures
# -----------------------------------------------------------------------------
def _load_all_horizon(name):
    tag = TAGS[name]
    ar = load_ar(tag)
    lpb = load_loop(tag, "loop")
    rpl = load_loop(tag, "replay")
    tf = load_tf(tag)
    for d, mode in ((ar, "ar"), (lpb, "loop"), (rpl, "replay"), (tf, "tf")):
        if d is not None:
            d["mode"] = mode
            if d["dh"].shape[1] > 4:
                d["dh"], d["layers"] = _pick4(d["dh"], d["layers"])
    return ar, tf, rpl, lpb


def _plot_horizon_panel(ax, d, title, mark_div=True, show_legend=False):
    dh = np.maximum(d["dh"], 1e-12)
    layers = d["layers"]
    nlay = dh.shape[1]
    cols = LAYER_COLS_4 if nlay <= 4 else plt.cm.viridis(np.linspace(0.05, 0.95, nlay))
    t = np.arange(1, dh.shape[-1])
    for li in range(nlay):
        a = np.median(dh[:, li, :], axis=0)
        ax.loglog(t, a[1:], lw=1.6, color=cols[li], label=rf"$\ell={layers[li]}$")
    # median-onset vertical line removed per author request (2026-12-08)
    _plain_log_y(ax)
    ax.set_title(title, loc="left")
    if show_legend:
        ax.legend(loc="best", fontsize=11.0)
    ax.grid(alpha=0.25, which="both")


def build_long_horizon_figures():
    data = {m: _load_all_horizon(m) for m in CANONICAL_MODELS}

    # 2x2 per model (used in paper: DeepSeek-1.5B, randQwen, Qwen3-14B)
    slots = ["(a) independent AR", "(b) teacher-forced", "(c) replay", "(d) closed loop"]
    for name in ["DeepSeek-1.5B", "randQwen", "Qwen3-14B"]:
        ds = data[name]
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), sharex=True)
        for idx, (ax, d, lbl) in enumerate(zip(axes.flat, ds, slots)):
            _plot_horizon_panel(ax, d, lbl, mark_div=True, show_legend=(idx == 0))
        fig.supxlabel(r"generated token $t$", y=0.04)
        fig.supylabel(r"$\|\delta h_\ell(t)\|$", x=0.01)
        fig.tight_layout(rect=(0.025, 0.09, 1.0, 1.0))
        save_pub(fig, f"long_horizon_ar_{TAGS[name]}")

    # 3x4 grids for each mode (TF, loop, replay, independent AR)
    mode_specs = [
        (0, "long_horizon_ind_grid", True),
        (1, "long_horizon_tf_grid", False),
        (3, "long_horizon_loop_grid", False),
        (2, "long_horizon_replay_grid", False),
    ]
    layer_labels = [r"$\ell \approx L/4$", r"$\ell \approx L/2$", r"$\ell \approx 3L/4$", r"$\ell \approx L$"]
    for slot_idx, fname, mark_div in mode_specs:
        fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.8), sharex=True)
        for i, (ax, name) in enumerate(zip(axes.flat, CANONICAL_MODELS)):
            d = data[name][slot_idx]
            _plot_horizon_panel(ax, d, name, mark_div=mark_div, show_legend=False)
        handles = [plt.Line2D([0], [0], color=c, lw=2.0) for c in LAYER_COLS_4]
        _shared_legend(fig, handles, layer_labels, ncol=4, y=1.01)
        fig.supxlabel(r"generated token $t$", y=0.04)
        fig.supylabel(r"$\|\delta h_\ell(t)\|$", x=0.01)
        fig.tight_layout(rect=(0.025, 0.10, 1.0, 0.94))
        save_pub(fig, fname)

    # ECDF of token divergence
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.8), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        ar, _tf, rpl, lpb = data[name]
        for d, key in ((ar, "ar"), (lpb, "loop"), (rpl, "replay")):
            if d is None or d.get("top1_rows") is None:
                continue
            fd = div_stats(d["top1_rows"])["onset"]
            T = d["T"]
            st = MODE_STYLE[key]
            if np.any(fd >= 0):
                xs = np.sort(np.where(fd >= 0, fd, T))
                ys = np.arange(1, len(xs) + 1) / len(xs)
                ax.step(xs, ys, where="post", color=st["color"], ls=st["ls"], lw=1.7)
            else:
                ax.plot([0, T], [0, 0], color=st["color"], ls=st["ls"], lw=1.7)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(-0.5, 1630)
        ax.set_ylim(-0.02, 1.04)
        ax.set_title(name)
        ax.grid(alpha=0.25, which="both")
    handles = [
        plt.Line2D([0], [0], color=MODE_STYLE[k]["color"], ls=MODE_STYLE[k]["ls"], lw=2.0)
        for k in ("ar", "loop", "replay")
    ]
    labels = [MODE_STYLE[k]["label"] for k in ("ar", "loop", "replay")]
    _shared_legend(fig, handles, labels, ncol=3, y=1.01)
    fig.supxlabel(r"first divergence step $t$", y=0.04)
    fig.supylabel("diverged fraction", x=0.01)
    fig.tight_layout(rect=(0.025, 0.10, 1.0, 0.94))
    save_pub(fig, "long_horizon_divergence_ecdf")

    # Mode summary heatmap
    frac = np.full((len(CANONICAL_MODELS), 3), np.nan)
    for i, name in enumerate(CANONICAL_MODELS):
        for j, d in enumerate((data[name][0], data[name][2], data[name][3])):
            s = summary(d)
            if s and "frac" in s:
                frac[i, j] = s["frac"]
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    im = ax.imshow(frac, cmap="RdYlBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.set_xticks(range(3), ["independent AR", "replay", "closed loop"])
    ax.set_yticks(range(len(CANONICAL_MODELS)), CANONICAL_MODELS)
    for i in range(len(CANONICAL_MODELS)):
        for j in range(3):
            v = frac[i, j]
            txt_col = "white" if (v < 0.15 or v > 0.78) else "black"
            ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=11.0, color=txt_col)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("diverged fraction")
    fig.tight_layout()
    save_pub(fig, "long_horizon_mode_summary")


# -----------------------------------------------------------------------------
# 4. long_horizon_onset_concentration
# -----------------------------------------------------------------------------
def build_onset_concentration():
    def concentration(d):
        if d is None or d.get("top1_rows") is None:
            return None
        on = div_stats(d["top1_rows"])["onset"]
        ok = on >= 0
        if not ok.any():
            return None
        t, c = Counter(on[ok].tolist()).most_common(1)[0]
        return c / ok.sum(), t, int(ok.sum())

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    y = np.arange(len(CANONICAL_MODELS))[::-1]
    h = 0.36
    for j, (key, loader) in enumerate((("ar", load_ar), ("loop", lambda tg: load_loop(tg, "loop")))):
        vals, toks, ns = [], [], []
        for name in CANONICAL_MODELS:
            c = concentration(loader(TAGS[name]))
            vals.append(c[0] if c else np.nan)
            toks.append(c[1] if c else -1)
            ns.append(c[2] if c else 0)
        yy = y + (0.5 - j) * h
        st = MODE_STYLE[key]
        ax.barh(yy, vals, height=h, color=st["color"], label=st["label"])
        for yi, v, t, n in zip(yy, vals, toks, ns):
            if np.isfinite(v):
                ax.text(v + 0.015, yi, f"t={t} ({n})", va="center", fontsize=9.8, color="#222222")
    ax.set_yticks(y, CANONICAL_MODELS)
    ax.set_xlim(0, 1.24)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("share at dominant onset token")
    ax.axvline(1.0, color="#bbbbbb", lw=0.9)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    fig.tight_layout()
    save_pub(fig, "long_horizon_onset_concentration")


# -----------------------------------------------------------------------------
# 5. long_horizon_4k_deepseek
# -----------------------------------------------------------------------------
def build_4k_deepseek():
    p4k = os.path.join(HERE, "results", "local_data", "a1_4k_test.npz")
    d4k = np.load(p4k, allow_pickle=True)
    A = np.maximum(d4k["dh_norm"][0].astype(float), 1e-12)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    t = np.arange(1, A.shape[-1])
    for li, c in zip(range(A.shape[1]), LAYER_COLS_4):
        a = np.median(A[:, li, :], axis=0)
        ax.loglog(t, a[1:], lw=1.7, color=c, label=rf"$\ell={int(d4k['layers'][li])}$")
    ax.set_xlabel(r"generated token $t$")
    ax.set_ylabel(r"$\|\delta h_\ell(t)\|$")
    _plain_log_y(ax)
    ax.set_title("DeepSeek-1.5B", loc="left")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    save_pub(fig, "long_horizon_4k_deepseek")


# -----------------------------------------------------------------------------
# 6. pack_time_layers_controls & pack_time_all_models
# -----------------------------------------------------------------------------
def _tf_curve(n):
    ctrl = {
        "Mamba-130m": "results_big_small/ctrl_Mamba_130m.npz",
        "Pythia-410m": "results_big_small/ctrl_Pythia_410m.npz",
        "randQwen": "results_big_small/ctrl_randQwen.npz",
    }
    if n in SMALL:
        z = a1(n)
        ri = int(np.argmin(np.abs(z["radii"] - 0.1)))
        return z["med"][ri], z["layers"]
    if n in BIG:
        z = big(n)
        return z["dh_med"], z["layers"]
    if n in ctrl:
        z = load(ctrl[n])
        ri = int(np.argmin(np.abs(z["radii"] - 0.1)))
        return z["dh_med"][ri], z["layers"]
    return None, None


def build_time_figures():
    # 3x4 layer-resolved TF controls
    models_11 = [m for m in CANONICAL_MODELS if m != "Qwen3.5-9B"]
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.6), sharex=True)
    for ax, n in zip(axes.flat, models_11):
        med, lay = _tf_curve(n)
        idx = [1, len(lay) // 2, len(lay) - 1]
        for j, c in zip(idx, LAYER_COLS_3):
            a = med[j]
            a = a / max(a[1], 1e-30)
            ax.plot(np.arange(len(a)), a, color=c, lw=1.4, label=rf"$\ell={lay[j]}$")
        ax.set_yscale("log")
        _plain_log_y(ax)
        ax.set_xlim(0, 300)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y * 1.75)
        ax.set_title(n)
        ax.grid(True, which="both", alpha=0.25)
    for j in range(len(models_11), 12):
        axes.flat[j].axis("off")
    axes.flat[7].tick_params(labelbottom=True)
    _handles = [plt.Line2D([0], [0], color=c, lw=1.8) for c in LAYER_COLS_3]
    _shared_legend(fig, _handles, ["first saved $\\ell$", "middle $\\ell$", "last $\\ell$"], ncol=3, y=1.015)
    fig.supxlabel(r"generated token $t$", y=0.04)
    fig.supylabel(r"$\|\delta h_\ell(t)\| / \|\delta h_\ell(1)\|$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.09, 1.0, 1.0))
    save_pub(fig, "pack_time_layers_controls")

    # 2x4 last-layer TF across 8 trained models
    models_8 = [m for m in CANONICAL_MODELS if m in SMALL or m in BIG]
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.6), sharex=True)
    for ax, n in zip(axes.flat, models_8):
        med, _lay = _tf_curve(n)
        a = med[-1]
        a = a / max(a[1], 1e-30)
        ax.plot(np.arange(len(a)), a, color=MODEL_COL[n], lw=1.6)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_yscale("log")
        _plain_log_y(ax)
        ax.set_xlim(0, 300)
        ax.set_title(n)
        ax.grid(True, which="both", alpha=0.25)
    fig.supxlabel(r"generated token $t$", y=0.04)
    fig.supylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.09, 1.0, 1.0))
    save_pub(fig, "pack_time_all_models")


# -----------------------------------------------------------------------------
# 7. Closed soft-loop figures
# -----------------------------------------------------------------------------
def _get_soft(n, T=1.0, mode="loop"):
    for TT, z, _m in soft_runs(n, mode):
        if abs(TT - T) < 1e-9:
            return z
    return None


def _arr_last(z):
    return z["dh"][:, -1, :].astype(float) if z is not None else None


def _loop_metrics(a):
    aa = np.maximum(a, 1e-30)
    la = np.log(aa / aa[:, [1]])
    return {"M": np.mean(la[:, 1:], axis=1)}


def build_loop_loglog_ds15():
    zc = np.load(os.path.join(HERE, "results/longloop/ds15/T1.0/loop/softloop.npz"), allow_pickle=True)
    zr = np.load(os.path.join(HERE, "results/longloop/ds15/T1.0/replay/softloop.npz"), allow_pickle=True)
    ac = zc["dh"][:, -1, :].astype(float)
    ac = ac / np.maximum(ac[:, [1]], 1e-30)
    ar = zr["dh"][:, -1, :].astype(float)
    ar = ar / np.maximum(ar[:, [1]], 1e-30)
    T = min(ac.shape[1], ar.shape[1])
    ac, ar = ac[:, :T], ar[:, :T]
    t = np.arange(T)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))

    ax = axes[0]
    for a, key in ((ac, "loop"), (ar, "replay")):
        st = MODE_STYLE[key]
        m = np.median(a, axis=0)
        lo, hi = np.percentile(a, [25, 75], axis=0)
        ax.fill_between(t[1:], np.maximum(lo[1:], 1e-8), hi[1:], color=st["color"], alpha=0.14, lw=0)
        ax.plot(t[1:], m[1:], color=st["color"], ls=st["ls"], lw=1.7, label=st["label"])
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"step $t$")
    ax.set_ylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$")
    ax.set_title("(a) DeepSeek-1.5B", loc="left")
    ax.legend(loc="upper left")
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    rat = ac / np.maximum(ar, 1e-30)
    rm = np.median(rat, axis=0)
    rlo, rhi = np.percentile(rat, [25, 75], axis=0)
    ax.fill_between(t[1:], np.maximum(rlo[1:], 1e-8), rhi[1:], color="#2ca02c", alpha=0.15, lw=0)
    ax.plot(t[1:], rm[1:], color="#2ca02c", lw=1.5, label="median ratio")

    lm = np.median(np.log(np.maximum(rat, 1e-30)), axis=0)
    def sat(tt, L, tau):
        return L * (1.0 - np.exp(-tt / tau))
    popt, _ = curve_fit(sat, t[1:], lm[1:], p0=[max(lm[-1], 1.0), 50.0],
                        bounds=([0.0, 0.5], [60.0, 5e4]), maxfev=40000)
    tt = np.linspace(1, T - 1, 400)
    ax.plot(tt, np.exp(sat(tt, *popt)), "k--", lw=1.5, label="saturating fit")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_yscale("log")
    ax.set_xlabel(r"step $t$")
    ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$")
    ax.set_title("(b)", loc="left")
    ax.legend(loc="lower right")
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout(w_pad=2.0)
    save_pub(fig, "pack_loop_loglog_ds15")


def build_loop_metric_M():
    models = [
        m for m in CANONICAL_MODELS
        if m in ("DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
                 "Qwen3.5-9B", "Mamba-130m", "Pythia-410m", "randQwen")
    ]
    sample_tags = {
        "DeepSeek-1.5B": "ds15", "Qwen2.5-3B": "qwen25_3b", "Qwen3-4B": "qwen3_4b",
        "Phi-4-mini": "phi4mini", "Mamba-130m": "mamba130", "Pythia-410m": "pythia410",
    }
    labels, series = [], []
    for n in models:
        z = _get_soft(n, 1.0, "loop")
        if z is None:
            continue
        zr = _get_soft(n, 1.0, "replay")
        labels.append(n)
        mC = np.median(_loop_metrics(_arr_last(z))["M"])
        mR = np.median(_loop_metrics(_arr_last(zr))["M"]) if zr is not None else np.nan
        p = os.path.join(HERE, "results/softloop_sample", sample_tags.get(n, ""), "crn_T1.0", "softloop.npz")
        mCRN = (np.median(_loop_metrics(dict(np.load(p, allow_pickle=True))["dh"][:, -1, :].astype(float))["M"])
                if os.path.exists(p) else np.nan)
        series.append([mC, mCRN, mR])
    series = np.array(series, float)

    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    x = np.arange(len(labels))
    for j, key in enumerate(("loop", "crn", "replay")):
        st = MODE_STYLE[key]
        ax.bar(x + (j - 1) * 0.26, series[:, j], width=0.25, color=st["color"], label=st["label"])
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(r"$M = \langle \log a_t \rangle_t$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save_pub(fig, "pack_loop_metric_M")


def build_loop_sampling_modes():
    models = [
        m for m in CANONICAL_MODELS
        if m in ("DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
                 "Mamba-130m", "Pythia-410m", "randQwen")
    ]

    def mode_curve(tag, mode):
        for root in ("results/longloop_v3", "results/longloop"):
            d = os.path.join(HERE, root, tag, "T1.0", mode)
            p = os.path.join(d, "softloop.npz")
            if os.path.exists(p):
                z = np.load(p, allow_pickle=True)
                a = z["dh"][:, -1, :].astype(float)
                return a / np.maximum(a[:, [1]], 1e-30)
        return None

    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.6), sharex=True)
    for ax, name in zip(axes.flat, models):
        tag = TAGS[name]
        for mode, ls in (("loop", "-"), ("crn", "--"), ("replay", ":")):
            a = mode_curve(tag, mode)
            if a is None:
                continue
            Tmax = min(a.shape[1], 601)
            a = a[:, :Tmax]
            t = np.arange(Tmax)
            m = np.median(a, axis=0)
            lo, hi = np.percentile(a, [25, 75], axis=0)
            c = MODE_STYLE[mode]["color"]
            ax.fill_between(t[1:], np.maximum(lo[1:], 1e-8), hi[1:], color=c, alpha=0.11, lw=0)
            ax.plot(t[1:], m[1:], color=c, ls=ls, lw=1.6)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 600)
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.25)

    # Put clean shared legend inside the 8th slot
    axes[0, 3].tick_params(labelbottom=True)
    ax_leg = axes.flat[7]
    ax_leg.axis("off")
    handles = [
        plt.Line2D([0], [0], color=MODE_STYLE[m]["color"], ls=ls, lw=2.2)
        for m, ls in (("loop", "-"), ("crn", "--"), ("replay", ":"))
    ]
    labels = [MODE_STYLE[m]["label"] for m in ("loop", "crn", "replay")]
    ax_leg.legend(handles, labels, loc="center", fontsize=13.5, frameon=False)

    fig.supxlabel(r"step $t$", y=0.04)
    fig.supylabel(r"$\|\delta h_L(t)\| / \|\delta h_L(1)\|$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.09, 1.0, 1.0))
    save_pub(fig, "pack_loop_sampling_modes_t600_loglog")


def build_loop_ratio_grids():
    def sat_curve(tt, L, tau):
        return L * (1.0 - np.exp(-tt / tau))

    ratio_data = {}
    for name in CANONICAL_MODELS:
        ac, ar, _ds = gather(name, T="T1.0")
        if ac is None:
            continue
        rat = ac / np.maximum(ar, 1e-30)
        with np.errstate(all="ignore"):
            med = np.nanmedian(rat, axis=0)
            lo = np.nanpercentile(rat, 25, axis=0)
            hi = np.nanpercentile(rat, 75, axis=0)
            lm = np.nanmedian(np.log(np.maximum(rat, 1e-30)), axis=0)
        t = np.arange(len(med))
        ok = np.isfinite(lm) & (t >= 1)
        fit_info = None
        if ok.sum() >= 10:
            try:
                popt, _ = curve_fit(
                    sat_curve, t[ok], lm[ok],
                    p0=[max(float(lm[ok][-1]), 0.5), 50.0],
                    bounds=([0.0, 0.5], [60.0, 1e5]), maxfev=40000,
                )
                fit_info = dict(L=float(popt[0]), tau=float(popt[1]))
            except Exception:
                fit_info = None
        ratio_data[name] = dict(t=t, med=med, lo=lo, hi=hi, fit=fit_info)

    for logy, fname in ((True, "pack_loop_ratio_per_model_linlog"),
                        (False, "pack_loop_ratio_per_model_linlin")):
        fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.8))
        for ax, name in zip(axes.flat, CANONICAL_MODELS):
            d = ratio_data[name]
            t, med, lo, hi = d["t"][1:], d["med"][1:], d["lo"][1:], d["hi"][1:]
            if logy:
                lo_p, med_p, hi_p = np.maximum(lo, 1e-8), np.maximum(med, 1e-8), np.maximum(hi, 1e-8)
            else:
                lo_p, med_p, hi_p = lo, med, hi
            c = MODEL_COL[name]
            ax.fill_between(t, lo_p, hi_p, color=c, alpha=0.18, lw=0)
            ax.plot(t, med_p, color=c, lw=1.6)
            if d["fit"] is not None:
                tt = np.linspace(1, len(d["t"]) - 1, 300)
                yy = np.exp(sat_curve(tt, d["fit"]["L"], d["fit"]["tau"]))
                ax.plot(tt, yy, "k--", lw=1.3)
            ax.axhline(1.0, color="k", ls=":", lw=0.8)
            if logy:
                ax.set_yscale("log")
            ax.set_title(name)
            ax.grid(True, which="both", alpha=0.25)
        handles = [
            plt.Line2D([0], [0], color="#444444", lw=2.0),
            plt.Line2D([0], [0], color="k", ls="--", lw=1.6),
        ]
        _shared_legend(fig, handles, ["median (IQR)", "saturating fit"], ncol=2, y=1.01)
        fig.supxlabel(r"step $t$", y=0.04)
        fig.supylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$", x=0.01)
        fig.tight_layout(rect=(0.025, 0.10, 1.0, 0.94))
        save_pub(fig, fname)


def build_loop_metric_T_fsle_finitetime():
    models = [
        m for m in CANONICAL_MODELS
        if m in ("DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
                 "Qwen3.5-9B", "Mamba-130m", "Pythia-410m", "randQwen")
    ]

    # Metric vs T
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.6), sharex=True)
    for ax, n in zip(axes.flat, models):
        Ts, mc, mr = [], [], []
        for T, z, _m in soft_runs(n):
            if T < 1e-3:
                continue
            Ts.append(T)
            mc.append(np.median(_loop_metrics(_arr_last(z))["M"]))
        for T, z, _m in soft_runs(n, "replay"):
            if T < 1e-3:
                continue
            mr.append((T, np.median(_loop_metrics(_arr_last(z))["M"])))
        ax.plot(Ts, mc, "o-", color=MODE_STYLE["loop"]["color"], ms=4.5, lw=1.7)
        if mr:
            tt, vv = zip(*sorted(mr))
            ax.plot(tt, vv, "s--", color=MODE_STYLE["replay"]["color"], ms=4.0, lw=1.6)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(n)
        ax.grid(True, which="both", alpha=0.25)
    handles = [
        plt.Line2D([0], [0], color=MODE_STYLE["loop"]["color"], marker="o", ls="-", lw=1.8),
        plt.Line2D([0], [0], color=MODE_STYLE["replay"]["color"], marker="s", ls="--", lw=1.8),
    ]
    _shared_legend(fig, handles, [MODE_STYLE["loop"]["label"], MODE_STYLE["replay"]["label"]], ncol=2, y=1.01)
    fig.supxlabel(r"temperature $T$", y=0.04)
    fig.supylabel(r"$M$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.11, 1.0, 0.92))
    save_pub(fig, "pack_loop_metric_T")

    # FSLE
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.6))
    S = np.array([2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    for ax, n in zip(axes.flat, models):
        ac, ar, _u = gather(n, "T1.0")
        for key, a in (("loop", ac), ("replay", ar)):
            if a is None:
                continue
            med, frac = [], []
            for sv in S:
                ts = [np.where(a[d] > sv)[0][0] for d in range(a.shape[0]) if np.any(a[d] > sv)]
                med.append(np.median(ts) if ts else np.nan)
                frac.append(len(ts) / a.shape[0])
            med = np.array(med, float)
            frac = np.array(frac)
            ok = np.isfinite(med) & (med > 0)
            if not ok.any():
                continue
            rr = np.log(S[ok]) / med[ok]
            st = MODE_STYLE[key]
            ax.plot(np.log(S[ok]), rr, ls=st["ls"], color=st["color"], lw=1.6)
            solid = ok & (frac >= 0.3)
            hollow = ok & (frac < 0.3)
            ax.plot(np.log(S[solid]), rr[frac[ok] >= 0.3], "o", color=st["color"], ms=4.8)
            ax.plot(np.log(S[hollow]), rr[frac[ok] < 0.3], "o", mfc="white", mec=st["color"], mew=1.4, ms=5.0)
        ax.set_title(n)
        ax.grid(alpha=0.25)
    handles = [
        plt.Line2D([0], [0], color=MODE_STYLE["loop"]["color"], marker="o", ls="-", lw=1.8),
        plt.Line2D([0], [0], color=MODE_STYLE["replay"]["color"], marker="o", ls="--", lw=1.8),
    ]
    _shared_legend(fig, handles, [MODE_STYLE["loop"]["label"], MODE_STYLE["replay"]["label"]], ncol=2, y=1.01)
    fig.supxlabel(r"$\log S$", y=0.04)
    fig.supylabel(r"$\log S / t_S$ (nats/step)", x=0.01)
    fig.tight_layout(rect=(0.025, 0.11, 1.0, 0.92))
    save_pub(fig, "pack_loop_fsle")

    # Finite-time exponent Lambda(tau)
    def get_curve(n, mode):
        for T, z, _m in soft_runs(n, mode):
            if abs(T - 1.0) < 1e-9:
                a = np.median(z["dh"][:, -1, :].astype(float), axis=0)
                return a / max(a[1], 1e-30)
        ac, ar, _ = gather(n, "T1.0")
        arr = ac if mode == "loop" else ar
        return np.median(arr, axis=0) if arr is not None else None

    def finitetime(a, taus):
        out = []
        for tau in taus:
            if len(a) <= tau + 1:
                out.append(np.nan)
                continue
            lam = np.log(np.maximum(a[tau:], 1e-30)) - np.log(np.maximum(a[:-tau], 1e-30))
            out.append(np.mean(lam) / tau)
        return np.array(out)

    taus = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120])
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.6), sharex=True)
    for ax, n in zip(axes.flat, models):
        for key in ("loop", "replay"):
            a = get_curve(n, key)
            if a is None:
                continue
            st = MODE_STYLE[key]
            ax.plot(taus, finitetime(a, taus), marker=st["marker"], ls=st["ls"],
                    color=st["color"], ms=4.2, lw=1.6)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(n)
        ax.grid(True, which="both", alpha=0.25)
    handles = [
        plt.Line2D([0], [0], color=MODE_STYLE[k]["color"], marker=MODE_STYLE[k]["marker"],
                   ls=MODE_STYLE[k]["ls"], lw=1.8)
        for k in ("loop", "replay")
    ]
    _shared_legend(fig, handles, [MODE_STYLE[k]["label"] for k in ("loop", "replay")], ncol=2, y=1.01)
    fig.supxlabel(r"lag $\tau$", y=0.04)
    fig.supylabel(r"$\Lambda(\tau)$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.11, 1.0, 0.92))
    save_pub(fig, "pack_loop_finitetime")


def build_selfreg_figures():
    selfreg_tags = {
        "DeepSeek-1.5B": "ds15", "Qwen2.5-3B": "qwen25_3b", "Qwen3-4B": "qwen3_4b",
        "Phi-4-mini": "phi4mini", "Qwen3.5-9B": "qwen35_9b",
        "Mamba-130m": "mamba130", "Pythia-410m": "pythia410", "randQwen": "randqwen",
        "DeepSeek-14B": "ds14", "Qwen3-14B": "qwen314",
    }

    def best_path(tag):
        for root in ("results/longloop", "results/softloop"):
            for sub in sorted(glob.glob(os.path.join(HERE, root, tag, "T1.0*")), key=len, reverse=True):
                p = os.path.join(sub, "loop", "softloop.npz") if root.endswith("longloop") else os.path.join(sub, "softloop.npz")
                if os.path.exists(p):
                    return p
        return None

    def roll(x, w=21):
        if len(x) <= w:
            return x
        p = w // 2
        return np.convolve(np.pad(x, p, mode="edge"), np.ones(w) / w, mode="valid")

    def plot_stack(models, fname, logx):
        data = {}
        for n in models:
            p = best_path(selfreg_tags[n])
            if p:
                data[n] = dict(np.load(p, allow_pickle=True))
        n_rows = len(data)
        fig, axes = plt.subplots(n_rows, 1, figsize=(8.8, 2.3 * n_rows + 0.5), sharex=False)
        for idx, (ax, (n, z)) in enumerate(zip(np.atleast_1d(axes), data.items())):
            a = np.median(z["dh"][:, -1, :].astype(float), axis=0)
            a = a / max(a[1], 1e-30)
            m = z["m_ref"].astype(float)
            t = np.arange(len(a))
            if logx:
                ax.plot(t[1:], np.maximum(a[1:], 1e-6), color="#d62728", lw=1.5)
                ax.set_xscale("log")
                ax.set_xlim(1, len(a) - 1)
            else:
                ax.plot(t, np.maximum(a, 1e-6), color="#d62728", lw=1.5)
                ax.set_xlim(0, len(a) - 1)
            ax.set_yscale("log")
            _decade_ylim(ax, np.maximum(a, 1e-6))
            ax.set_ylabel(r"$a_t$", color="#d62728")
            ax.tick_params(axis="y", colors="#d62728")
            ax.grid(True, which="both", alpha=0.2)

            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.spines["left"].set_visible(False)
            mm = roll(m, 21)
            if logx:
                ax2.plot(t[1:], mm[1:], color="#1f77b4", lw=1.2)
            else:
                ax2.plot(t, mm, color="#1f77b4", lw=1.2)
            ax2.axhline(1.0, color="k", ls=":", lw=0.8)
            ax2.set_yscale("log")
            _decade_ylim(ax2, mm)
            ax2.set_ylabel(r"$m_t$", color="#1f77b4")
            ax2.tick_params(axis="y", colors="#1f77b4")

            frac = float(np.mean(m < 1.0))
            ax.set_title(f"{n}  ($m_t < 1$: {100*frac:.0f}%)", loc="left")
            if idx == n_rows - 1:
                ax.set_xlabel(r"step $t$")
        handles = [
            plt.Line2D([0], [0], color="#d62728", lw=2.0),
            plt.Line2D([0], [0], color="#1f77b4", lw=1.8),
        ]
        _shared_legend(fig, handles, [r"response $a_t$", r"logit margin $m_t$"], ncol=2, y=1.01)
        fig.tight_layout(rect=(0, 0, 1, 0.985 if n_rows > 2 else 0.94))
        save_pub(fig, fname)

    small_ctrl = [
        m for m in CANONICAL_MODELS
        if m in ("DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
                 "Qwen3.5-9B", "Mamba-130m", "Pythia-410m", "randQwen")
    ]
    plot_stack(small_ctrl, "pack_loop_selfreg", logx=True)
    plot_stack(["DeepSeek-14B", "Qwen3-14B"], "pack_loop_selfreg_big", logx=False)


# -----------------------------------------------------------------------------
# 8. Lossless PDF wrap for legacy thesis plots_new/deepseek PNGs (no raw data in repo)
# -----------------------------------------------------------------------------
def wrap_legacy_plots_new():
    mapping = [
        ("writing/Chaos_in_LLM/plots_new/deepseek/jacobians_MLP/jacobian_together_jacobian_base_All_Prompts_Aggregated_aggregated_harmonic_xscale-linear_yscale-log.png",
         "mlp_jacobian_layers.pdf"),
        ("writing/Chaos_in_LLM/plots_new/deepseek/jacobians_MLP/mft_comparison_jacobian_base_All_Prompts_Aggregated_aggregated_xscale-linear_yscale-log.png",
         "mlp_mft_comparison.pdf"),
        ("writing/Chaos_in_LLM/plots_new/deepseek/jacobians_attn/attn_spectral_norms_jacobian_base_aggregated_harmonic_xscale-linear_yscale-log.png",
         "attn_jacobian_layers.pdf"),
        ("writing/Chaos_in_LLM/plots_new/deepseek/perturbations/single_token_perturb_all_All_Prompts_Aggregated_aggregated_scaling_rainbow_median_xscale-log_yscale-log.png",
         "perturb_scaling_r.pdf"),
        ("writing/Chaos_in_LLM/plots_new/deepseek/mft-check/mft_validation_plot_assumption1_jacobian_base_All_Prompts_Aggregated_aggregated.png",
         "mft_assumption1_diag.pdf"),
        ("writing/Chaos_in_LLM/plots_new/deepseek/mft-check/mft_validation_plot_assumption2_jacobian_base_All_Prompts_Aggregated_aggregated.png",
         "mft_assumption2_cv.pdf"),
    ]
    for src_rel, out_name in mapping:
        src = os.path.join(HERE, src_rel)
        dst = os.path.join(PAPER_FIGDIR, out_name)
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            rgb.save(dst, "PDF", resolution=300.0)
        print(f"wrapped {out_name}")


def main():
    build_rotation_controls()
    build_depth_relative_grid()
    build_long_horizon_figures()
    build_onset_concentration()
    build_4k_deepseek()
    build_time_figures()
    build_loop_loglog_ds15()
    build_loop_metric_M()
    build_loop_sampling_modes()
    build_loop_ratio_grids()
    build_loop_metric_T_fsle_finitetime()
    build_selfreg_figures()
    wrap_legacy_plots_new()
    print("ALL PAPER FIGURES BUILT SUCCESSFULLY")


if __name__ == "__main__":
    main()
