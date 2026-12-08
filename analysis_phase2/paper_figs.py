"""Regenerate the paper's long-horizon / closed-loop figures from the new
campaigns, into writing/Chaos_in_LLM/final_figures2 (PNG).

final_figures/ is copied first and only the figures that have new data are
overwritten.  Figures whose data did not change (depth, rotation, gate, time,
...) stay exactly as they are.  final_figures/ itself is never touched.

    python analysis_phase2/paper_figs.py
"""
import os
import shutil
from collections import Counter

import numpy as np

from summary import (CANONICAL_MODELS, HERE, NAME, TAGS, Summary, apply_pub_style,
                     fit_sat, plt, sat)

FIG1 = os.path.join(HERE, "writing", "Chaos_in_LLM", "final_figures")
FIG2 = os.path.join(HERE, "writing", "Chaos_in_LLM", "final_figures2")

MODE_STYLE = {
    "ar": dict(color="#1f77b4", ls="-", label="independent AR"),
    "loop": dict(color="#d62728", ls="-", label="closed loop"),
    "replay_ar": dict(color="#7f7f7f", ls="--", label="AR-orbit replay"),
    "replay_loop": dict(color="#2ca02c", ls="--", label="matched replay"),
    "tf": dict(color="#9467bd", ls=":", label="teacher forced"),
}
LAYER_COLS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
SLOTS = [("ar", "(a) independent AR"), ("tf", "(b) teacher-forced"),
         ("replay_loop", "(c) matched replay"), ("loop", "(d) closed loop")]


def save(fig, name):
    os.makedirs(FIG2, exist_ok=True)
    fig.savefig(os.path.join(FIG2, name), dpi=170, bbox_inches="tight",
                pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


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


def horizon_panel(ax, D, tag, kind, title, mark_div=True, show_legend=False):
    A, lay = layer_curve(D, tag, kind)
    if A is None:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#777777")
        ax.set_title(title, loc="left")
        return
    t = np.arange(1, A.shape[1])
    n = A.shape[0]
    cols = LAYER_COLS if n <= 4 else plt.cm.viridis(np.linspace(0.05, 0.95, n))
    for li in range(n):
        ax.loglog(t, np.maximum(A[li, 1:], 1e-12), lw=1.6, color=cols[li],
                  label=rf"$\ell={lay[li]}$" if li < len(lay) else None)
    a = onset(D, tag, kind)
    if mark_div and a is not None and (a >= 0).any():
        ax.axvline(max(float(np.median(a[a >= 0])), 1), color="#333333", ls=":",
                   lw=1.3)
    ax.set_title(title, loc="left")
    if show_legend:
        ax.legend(loc="best", fontsize=9.0)
    ax.grid(alpha=0.25, which="both")


# ---------------------------------------------------------------------------
# long-horizon figures
# ---------------------------------------------------------------------------
def build_long_horizon(D):
    # 2x2 per model, the four panels that test the feedback hypothesis
    for name in ["DeepSeek-1.5B", "randQwen", "Qwen3-14B"]:
        tag = TAGS[name]
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), sharex=True)
        for idx, (ax, (kind, lbl)) in enumerate(zip(axes.flat, SLOTS)):
            horizon_panel(ax, D, tag, kind, lbl, mark_div=True,
                          show_legend=(idx == 0))
        fig.supxlabel(r"generated token $t$", y=0.01)
        fig.supylabel(r"$a(t,\ell)=\|\delta h_t\|/\|\delta h_1\|$", x=0.01)
        fig.tight_layout(rect=(0.025, 0.03, 1.0, 1.0))
        save(fig, f"long_horizon_ar_{tag}.png")

    # 3x4 grids per mode
    for kind, fname, mark in [("ar", "long_horizon_ind_grid.png", True),
                             ("tf", "long_horizon_tf_grid.png", False),
                             ("replay_ar", "long_horizon_replay_grid.png", False),
                             ("replay_loop", "long_horizon_replay_loop_grid.png", False),
                             ("loop", "long_horizon_loop_grid.png", False)]:
        fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.8), sharex=True)
        for ax, name in zip(axes.flat, CANONICAL_MODELS):
            horizon_panel(ax, D, TAGS[name], kind, name, mark_div=mark)
        handles = [plt.Line2D([0], [0], color=c, lw=2.0) for c in LAYER_COLS]
        labels = [r"$\ell \approx L/4$", r"$\ell \approx L/2$",
                  r"$\ell \approx 3L/4$", r"$\ell \approx L$"]
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                   ncol=4, frameon=False)
        fig.supxlabel(r"generated token $t$", y=0.01)
        fig.supylabel(r"$a(t,\ell)$", x=0.01)
        fig.tight_layout(rect=(0.025, 0.03, 1.0, 0.96))
        save(fig, fname)

    # ECDF of the first divergence
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 7.8), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        for kind in ("ar", "loop", "replay_ar", "replay_loop"):
            fd = onset(D, TAGS[name], kind)
            if fd is None:
                continue
            st = MODE_STYLE[kind]
            T = 1600
            xs = np.sort(np.where(fd >= 0, fd, T))
            ys = np.arange(1, len(xs) + 1) / len(xs)
            ax.step(xs, ys, where="post", color=st["color"], ls=st["ls"], lw=1.7)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(-0.5, 1630)
        ax.set_ylim(-0.02, 1.04)
        ax.set_title(name)
        ax.grid(alpha=0.25, which="both")
    handles = [plt.Line2D([0], [0], color=MODE_STYLE[k]["color"],
                          ls=MODE_STYLE[k]["ls"], lw=2.0)
               for k in ("ar", "loop", "replay_ar", "replay_loop")]
    labels = [MODE_STYLE[k]["label"] for k in ("ar", "loop", "replay_ar",
                                              "replay_loop")]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=4, frameon=False)
    fig.supxlabel(r"first divergence step $t$", y=0.01)
    fig.supylabel("diverged fraction", x=0.01)
    fig.tight_layout(rect=(0.025, 0.03, 1.0, 0.96))
    save(fig, "long_horizon_divergence_ecdf.png")

    # mode summary heatmap
    kinds = ("ar", "replay_ar", "loop", "replay_loop")
    frac = np.full((len(CANONICAL_MODELS), len(kinds)), np.nan)
    for i, name in enumerate(CANONICAL_MODELS):
        for j, kind in enumerate(kinds):
            a = onset(D, TAGS[name], kind)
            if a is not None and len(a):
                frac[i, j] = float((a >= 0).mean())
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(frac, cmap="RdYlBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.set_xticks(range(len(kinds)), [MODE_STYLE[k]["label"] for k in kinds],
                  rotation=20, ha="right")
    ax.set_yticks(range(len(CANONICAL_MODELS)), CANONICAL_MODELS)
    for i in range(len(CANONICAL_MODELS)):
        for j in range(len(kinds)):
            v = frac[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                        fontsize=11.0,
                        color="white" if (v < 0.15 or v > 0.78) else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("diverged fraction")
    fig.tight_layout()
    save(fig, "long_horizon_mode_summary.png")

    # onset concentration
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    y = np.arange(len(CANONICAL_MODELS))[::-1]
    h = 0.36
    for j, kind in enumerate(("ar", "loop")):
        vals, toks, ns = [], [], []
        for name in CANONICAL_MODELS:
            a = onset(D, TAGS[name], kind)
            ok = a is not None and (a >= 0).any()
            if not ok:
                vals.append(np.nan); toks.append(-1); ns.append(0)
                continue
            on = a[a >= 0]
            t, c = Counter(on.tolist()).most_common(1)[0]
            vals.append(c / len(on)); toks.append(int(t)); ns.append(len(on))
        yy = y + (0.5 - j) * h
        st = MODE_STYLE[kind]
        ax.barh(yy, vals, height=h, color=st["color"], label=st["label"])
        for yi, v, t, n in zip(yy, vals, toks, ns):
            if np.isfinite(v):
                ax.text(v + 0.015, yi, f"t={t} ({n})", va="center", fontsize=9.8,
                        color="#222222")
    ax.set_yticks(y, CANONICAL_MODELS)
    ax.set_xlim(0, 1.24)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("share at dominant onset token")
    ax.axvline(1.0, color="#bbbbbb", lw=0.9)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    fig.tight_layout()
    save(fig, "long_horizon_onset_concentration.png")


# ---------------------------------------------------------------------------
# closed-loop ratio figures
# ---------------------------------------------------------------------------
def ratio_curves(D, tag, mult=1, temp=1.0, prompt=1, long=0):
    """Pooled median/IQR of log(a_closed/a_replay) over all matched pairs."""
    ms = D.pairs(label="loop_replay_loop", model=tag, mult=mult, temp=temp,
                 prompt=prompt, long=long)
    if not ms:
        return None
    stride, t0 = ms[0].get("stride", 1), ms[0].get("t0", 0)
    L = max(len(D.arr(m, "lr_med")) for m in ms)
    out = {}
    for field in ("lr_med", "lr_lo", "lr_hi"):
        A = np.full((len(ms), L), np.nan)
        for i, m in enumerate(ms):
            v = D.arr(m, field)
            if v is not None:
                A[i, :len(v)] = v
        with np.errstate(all="ignore"):
            out[field] = np.nanmedian(A, 0)
    t = t0 + np.arange(L) * stride
    return t, out["lr_med"], out["lr_lo"], out["lr_hi"]


def _ratio_panel(ax, D, tag, logy, show_label=False):
    rc = ratio_curves(D, tag)
    if rc is None:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#777777")
        ax.set_title(NAME[tag])
        return
    t, med, lo, hi = rc
    ratio = 10.0 ** med
    ax.fill_between(t, 10.0 ** lo, 10.0 ** hi, color="#2ca02c", alpha=0.16, lw=0)
    ax.plot(t, ratio, color="#2ca02c", lw=1.5,
            label="matched replay" if show_label else None)
    L, tau, _ = fit_sat(t, med)
    if np.isfinite(L):
        tt = np.linspace(t[0], t[-1], 300)
        ax.plot(tt, 10.0 ** sat(tt, L, tau), "k--", lw=1.0,
                label=(rf"$L_\infty$={L:.1f}, $\tau$={tau:.0f}"
                       if show_label else None))
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    if logy:
        ax.set_yscale("log")
    ax.set_title(NAME[tag])
    ax.grid(alpha=0.25, which="both")
    if show_label:
        ax.legend(fontsize=8)


def build_loop_ratios(D):
    for logy, fname in [(False, "pack_loop_ratio_per_model_linlin.png"),
                        (True, "pack_loop_ratio_per_model_linlog.png")]:
        fig, axes = plt.subplots(3, 4, figsize=(16.6, 10.6))
        for ax, name in zip(axes.flat, CANONICAL_MODELS):
            _ratio_panel(ax, D, TAGS[name], logy, show_label=(name == CANONICAL_MODELS[0]))
            ax.set_xlabel("step $t$")
            ax.set_ylabel(r"$a_\mathrm{closed}(t)/a_\mathrm{replay}(t)$")
        fig.suptitle(r"Feedback ratio $a_{\mathrm{closed}}/a_{\mathrm{replay}}$ with the matched replay"
                     + (r" (log--log)" if logy else r" (lin--lin)"), fontsize=11.4)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        save(fig, fname)

    for logy, fname in [(False, "pack_loop_ratio_all_linlin.png"),
                        (True, "pack_loop_ratio_all_linlog.png")]:
        fig, ax = plt.subplots(figsize=(11.6, 5.6))
        from summary import MODEL_COL
        n = 0
        for name in CANONICAL_MODELS:
            rc = ratio_curves(D, TAGS[name])
            if rc is None:
                continue
            n += 1
            t, med, lo, hi = rc
            c = MODEL_COL.get(name, "gray")
            ax.fill_between(t, 10.0 ** lo, 10.0 ** hi, color=c, alpha=0.09, lw=0)
            ax.plot(t, 10.0 ** med, color=c, lw=1.3, label=name)
        if not n:
            plt.close(fig)
            continue
        ax.axhline(1.0, color="k", ls=":", lw=0.9)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("step $t$")
        ax.set_ylabel(r"$a_\mathrm{closed}(t)/a_\mathrm{replay}(t)$")
        ax.set_title("all models, prompt 1, $T=1$, calibrated radius", loc="left")
        ax.legend(fontsize=7.4, ncol=2)
        ax.grid(alpha=0.25, which="both")
        save(fig, fname)

    # pack_loop_loglog_ds15: the figure the user compared against
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    rc = ratio_curves(D, "ds15")
    if rc is not None:
        t, med, lo, hi = rc
        ax.fill_between(t, 10.0 ** lo, 10.0 ** hi, color="#2ca02c", alpha=0.16, lw=0)
        ax.plot(t, 10.0 ** med, color="#2ca02c", lw=1.6,
                label=r"$a_\mathrm{closed}(t)/a_\mathrm{replay}(t)$")
        L, tau, r2 = fit_sat(t, med)
        tt = np.linspace(t[0], t[-1], 300)
        ax.plot(tt, 10.0 ** sat(tt, L, tau), "k--", lw=1.1,
                label=rf"$L_\infty$={L:.1f} nats, $\tau$={tau:.0f} ($R^2$={r2:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("step $t$")
    ax.set_ylabel(r"$a_\mathrm{closed}/a_\mathrm{replay}$")
    ax.set_title("DeepSeek-1.5B: closed loop vs matched replay (log--log)", loc="left")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which="both")
    save(fig, "pack_loop_loglog_ds15.png")


def _med_curve(D, tag, kind, field="a_med"):
    c, ms = D.curve(field, model=tag, prompt=1, kind=kind, temp=_temp(kind),
                    mult=1, long=0)
    return c[0] if c else None


def build_finitetime_fsle(D):
    # finite-time exponent from the median response curves
    taus = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120])
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for kind, c in [("loop", "#d62728"), ("replay_loop", "#2ca02c")]:
        acc = []
        for name in CANONICAL_MODELS:
            a = _med_curve(D, TAGS[name], kind)
            if a is None:
                continue
            v = []
            for tau in taus:
                if len(a) <= tau + 1:
                    v.append(np.nan); continue
                lam = np.log(np.maximum(a[tau:], 1e-30)) - np.log(np.maximum(a[:-tau], 1e-30))
                v.append(np.nanmean(lam) / tau)
            acc.append(v)
        if not acc:
            continue
        A = np.array(acc, float)
        ax.plot(taus, np.nanmedian(A, 0), "o-", color=c,
                label=("closed loop" if kind == "loop" else "matched replay"))
        ax.fill_between(taus, np.nanpercentile(A, 25, 0), np.nanpercentile(A, 75, 0),
                        color=c, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel(r"averaging window $\tau$ (tokens)")
    ax.set_ylabel(r"$\Lambda(\tau)=\frac{1}{\tau}\log\frac{a(t+\tau)}{a(t)}$")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("finite-time exponent, closed loop vs matched replay", loc="left")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which="both")
    save(fig, "pack_loop_finitetime.png")

    # FSLE: rate to reach a fixed separation, per model
    fig, axes = plt.subplots(3, 4, figsize=(16.6, 10.6))
    levels = np.logspace(-1, 3, 40)
    for ax, name in zip(axes.flat, CANONICAL_MODELS):
        for kind, c in [("loop", "#d62728"), ("replay_loop", "#2ca02c")]:
            a = _med_curve(D, TAGS[name], kind)
            if a is None:
                continue
            a = np.maximum(a, 1e-30)
            t = np.arange(len(a))
            tt, lam = [], []
            for d in levels:
                idx = np.nonzero(a >= d)[0]
                if not idx.size or idx[0] == 0:
                    continue
                tt.append(d)
                lam.append(np.log(d) / idx[0])
            if tt:
                ax.loglog(tt, lam, color=c, lw=1.4,
                          label=("closed" if kind == "loop" else "replay"))
        ax.set_title(name)
        ax.grid(alpha=0.25, which="both")
    axes.flat[0].legend(fontsize=8)
    fig.supxlabel(r"separation $\delta$", y=0.01)
    fig.supylabel(r"$\lambda(\delta)=\log\delta/\tau(\delta)$", x=0.01)
    fig.tight_layout(rect=(0.025, 0.03, 1.0, 1.0))
    save(fig, "pack_loop_fsle.png")


def main():
    apply_pub_style()
    if os.path.isdir(FIG1):
        os.makedirs(FIG2, exist_ok=True)
        for f in os.listdir(FIG1):
            src, dst = os.path.join(FIG1, f), os.path.join(FIG2, f)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
    D = Summary()
    print("loaded", len(D.metas), "entries")
    build_long_horizon(D)
    build_loop_ratios(D)
    build_finitetime_fsle(D)
    print("figures in", FIG2, ":", len(os.listdir(FIG2)))


if __name__ == "__main__":
    main()
