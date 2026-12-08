"""Response/amplification figures: closed loop vs its two replay controls.

a_c(t) = ||dh_t||/||dh_1|| for the closed loop, a_r(t) the same for a replay.
L(t) = log(a_c/a_r) is fitted with L_inf (1 - exp(-t/tau)).
"""
import numpy as np

from summary import (MODELS, MODE_COL, MODE_LABEL, NAME, fit_sat, med_curve,
                     plt, save, sat)


def _pairs(D, label, **kw):
    kw.setdefault("paired", 1)
    return D.pairs(label=label, **kw)


def _curve(D, label, **kw):
    ms = _pairs(D, label, **kw)
    curves = [D.arr(m, "lr_med") for m in ms]
    curves = [c for c in curves if c is not None]
    c = med_curve(curves)
    stride = ms[0].get("stride", 8) if ms else 8
    return c, stride, ms


def _fit_text(c, stride):
    if c is None:
        return "no data"
    t = (ms[0].get("t0", 0) if ms else 0) + np.arange(len(c)) * stride
    L, tau, r2 = fit_sat(t, c)
    return "$L_\\infty$=%.1f, $\\tau$=%d" % (L, tau)


def _plot_curve(ax, D, label, color, **kw):
    c, stride, ms = _curve(D, label, **kw)
    if c is None:
        return None
    t = (ms[0].get("t0", 0) if ms else 0) + np.arange(len(c)) * stride
    ax.plot(t[1:], c[1:], color=color, lw=1.5, label=MODE_LABEL.get(
        label.split("_")[-1] if False else {"loop_replay_loop": "replay_loop",
                                           "loop_replay_ar": "replay_ar",
                                           "ar_replay_ar": "replay_ar"}[label]))
    L = np.nanmax(c) if np.isfinite(c).any() else 1.0
    tt = np.linspace(1, t[-1], 300)
    try:
        from scipy.optimize import curve_fit
        sel = np.isfinite(c)
        popt, _ = curve_fit(sat, t[sel], c[sel], p0=[max(L, 0.5), 50.0],
                           bounds=([0, 0.5], [60, 1e5]), maxfev=40000)
        ax.plot(tt, sat(tt, *popt), color=color, lw=0.9, ls=":")
    except Exception:
        pass
    return len(ms)


def _grid(n, ncol=4, w=16.4, h=10.6):
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, h * nrow / 3))
    return fig, np.atleast_1d(axes).ravel()


def fig_ratio_grid(D, mult, name, title):
    models = [m for m in MODELS
              if _curve(D, "loop_replay_loop", model=m, mult=mult)[0] is not None
              or _curve(D, "loop_replay_ar", model=m, mult=mult)[0] is not None]
    if not models:
        return
    fig, axes = _grid(len(models))
    for ax, m in zip(axes, models):
        for label, col in [("loop_replay_loop", MODE_COL["replay_loop"]),
                          ("loop_replay_ar", MODE_COL["replay_ar"])]:
            c, stride, ms = _curve(D, label, model=m, mult=mult, temp=1.0,
                                  prompt=1, long=0)
            if c is None:
                ax.text(0.02, 0.05 + 0.12 * (label == "loop_replay_ar"),
                        "AR-orbit replay: none" if label == "loop_replay_ar"
                        else "matched replay: none", transform=ax.transAxes,
                        fontsize=6.6, color=col)
                continue
            t = (ms[0].get("t0", 0) if ms else 0) + np.arange(len(c)) * stride
            ax.plot(t[1:], c[1:], color=col, lw=1.5,
                    label="%s (%d dirs)" % (MODE_LABEL["replay_loop" if label ==
                                          "loop_replay_loop" else "replay_ar"],
                                          ms[0].get("n_dirs", 0)))
            L, tau, _ = fit_sat(t, c)
            tt = np.linspace(1, t[-1], 300)
            ax.plot(tt, sat(tt, L, tau), color=col, lw=0.9, ls=":")
            ax.text(0.03, 0.92 - 0.10 * (label == "loop_replay_ar"),
                    "$L_\\infty$=%.1f, $\\tau$=%d" % (L, tau),
                    transform=ax.transAxes, fontsize=7.0, color=col)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_title(NAME[m], fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.4, loc="lower right")
    for ax in axes[len(models):]:
        ax.axis("off")
    axes[0].set_ylabel("$L(t)=\\log(a_\\mathrm{closed}/a_\\mathrm{replay})$")
    fig.supxlabel("generated token $t$", fontsize=11)
    fig.suptitle(title + "  ($r=%d\\,r_\\mathrm{cal}$)" % mult, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, name)


def fig_ratio_all_m1(D):
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    n = 0
    for m in MODELS:
        c, stride, ms = _curve(D, "loop_replay_loop", model=m, mult=1, temp=1.0,
                              prompt=1, long=0)
        if c is None:
            continue
        n += 1
        from summary import MODEL_COL
        t = (ms[0].get("t0", 0) if ms else 0) + np.arange(len(c)) * stride
        ax.plot(t[1:], c[1:], lw=1.3, color=MODEL_COL.get(NAME[m], "gray"),
                label=NAME[m])
    if not n:
        plt.close(fig)
        return
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("generated token $t$")
    ax.set_ylabel("$L(t)=\\log(a_\\mathrm{closed}/a_\\mathrm{matched\\ replay})$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, ncol=2)
    ax.set_title("matched closed-loop replay, prompt 1, $r=r_\\mathrm{cal}$", loc="left")
    save(fig, "ratio_matched_all_m1.png")


def fig_linf_tau_vs_r(D):
    mults = [1, 2, 4, 8, 16]
    models = [m for m in MODELS if _pairs(D, "loop_replay_loop", model=m)]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for m in models:
        Ls, ts = [], []
        for mm in mults:
            ms = D.pair_fits(_pairs(D, "loop_replay_loop", model=m, mult=mm,
                                    temp=1.0, prompt=1, long=0))
            Ls.append(np.nanmedian([float(D.arr(x, "fit_L")) if D.arr(x, "fit_L") is not None else np.nan for x in ms]) if ms else np.nan)
            ts.append(np.nanmedian([float(D.arr(x, "fit_tau")) if D.arr(x, "fit_tau") is not None else np.nan for x in ms]) if ms else np.nan)
        if np.all(np.isnan(Ls)):
            continue
        from summary import MODEL_COL
        col = MODEL_COL.get(NAME[m], "gray")
        axes[0].plot(mults, Ls, "o-", color=col, label=NAME[m], ms=4)
        axes[1].plot(mults, ts, "o-", color=col, ms=4)
    for ax, lab in zip(axes, ["$L_\\infty$ (nats)", "rise time $\\tau$ (tokens)"]):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$r/r_\\mathrm{cal}$")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6.8, ncol=2)
    fig.suptitle("saturation of the feedback gain vs radius (matched replay)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "linf_tau_vs_r.png")


def fig_linf_tau_vs_T(D):
    Ts = [0.35, 0.5, 1.0, 2.0]
    models = [m for m in MODELS if _pairs(D, "loop_replay_loop", model=m)]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for m in models:
        Ls, ts = [], []
        for T in Ts:
            ms = D.pair_fits(_pairs(D, "loop_replay_loop", model=m, temp=T,
                                    mult=1, prompt=1, long=0))
            Ls.append(np.nanmedian([float(D.arr(x, "fit_L")) if D.arr(x, "fit_L") is not None else np.nan for x in ms]) if ms else np.nan)
            ts.append(np.nanmedian([float(D.arr(x, "fit_tau")) if D.arr(x, "fit_tau") is not None else np.nan for x in ms]) if ms else np.nan)
        if np.all(np.isnan(Ls)):
            continue
        from summary import MODEL_COL
        col = MODEL_COL.get(NAME[m], "gray")
        axes[0].plot(Ts, Ls, "o-", color=col, label=NAME[m], ms=4)
        axes[1].plot(Ts, ts, "o-", color=col, ms=4)
    for ax, lab in zip(axes, ["$L_\\infty$ (nats)", "rise time $\\tau$ (tokens)"]):
        ax.set_xscale("log")
        ax.set_xlabel("loop temperature $T$")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6.8, ncol=2)
    fig.suptitle("saturation vs temperature (matched replay, prompt 1)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "linf_tau_vs_T.png")


def fig_linf_by_prompt(D):
    prompts = sorted({m["prompt"] for m in D.pairs(label="loop_replay_loop")})
    if len(prompts) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for m in MODELS:
        Ls, ts = [], []
        for p in prompts:
            ms = D.pair_fits(_pairs(D, "loop_replay_loop", model=m, prompt=p,
                                    mult=1, temp=1.0, long=0))
            Ls.append(np.nanmedian([float(D.arr(x, "fit_L")) if D.arr(x, "fit_L") is not None else np.nan for x in ms]) if ms else np.nan)
            ts.append(np.nanmedian([float(D.arr(x, "fit_tau")) if D.arr(x, "fit_tau") is not None else np.nan for x in ms]) if ms else np.nan)
        if np.all(np.isnan(Ls)):
            continue
        from summary import MODEL_COL
        col = MODEL_COL.get(NAME[m], "gray")
        axes[0].plot(prompts, Ls, "o-", color=col, label=NAME[m], ms=4)
        axes[1].plot(prompts, ts, "o-", color=col, ms=4)
    for ax, lab in zip(axes, ["$L_\\infty$ (nats)", "rise time $\\tau$ (tokens)"]):
        ax.set_xlabel("prompt index")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6.6, ncol=2)
    fig.suptitle("prompt-to-prompt variation of the feedback saturation", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "linf_by_prompt.png")


def fig_long3000_ratio(D):
    models = [m for m in MODELS if _pairs(D, "loop_replay_loop", model=m, long=3000)]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    x = np.arange(len(models))
    L16, L30, T16, T30 = [], [], [], []
    for m in models:
        a = D.pair_fits(_pairs(D, "loop_replay_loop", model=m, long=0, mult=1,
                               prompt=1, temp=1.0))
        b = D.pair_fits(_pairs(D, "loop_replay_loop", model=m, long=3000, mult=1,
                               prompt=1, temp=1.0))
        L16.append(np.nanmedian([float(D.arr(x, "fit_L")) if D.arr(x, "fit_L") is not None else np.nan for x in a]) if a else np.nan)
        T16.append(np.nanmedian([float(D.arr(x, "fit_tau")) if D.arr(x, "fit_tau") is not None else np.nan for x in a]) if a else np.nan)
        L30.append(np.nanmedian([float(D.arr(x, "fit_L")) if D.arr(x, "fit_L") is not None else np.nan for x in b]))
        T30.append(np.nanmedian([float(D.arr(x, "fit_tau")) if D.arr(x, "fit_tau") is not None else np.nan for x in b]))
    for ax, y16, y30, lab in [(axes[0], L16, L30, "$L_\\infty$ (nats)"),
                             (axes[1], T16, T30, "rise time $\\tau$")]:
        ax.bar(x - 0.18, y16, 0.36, label="1600 tokens", color="#999999")
        ax.bar(x + 0.18, y30, 0.36, label="3000 tokens", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels([NAME[m] for m in models], rotation=25, ha="right")
        ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("does the horizon change the fitted saturation?", fontsize=12)
    save(fig, "linf_tau_long3000.png")


def fig_layer_ratio(D):
    models = [m for m in MODELS if D.has(model=m, kind="loop", mult=1, prompt=1,
                                         temp=1.0, long=0) and
              D.has(model=m, kind="replay_loop", mult=1, prompt=1, temp=1.0, long=0)]
    if not models:
        return
    fig, axes = _grid(len(models))
    for ax, m in zip(axes, models):
        al = D.curve("a_layers", model=m, kind="loop", mult=1, prompt=1, temp=1.0,
                     long=0)[0][0]
        ar = D.curve("a_layers", model=m, kind="replay_loop", mult=1, prompt=1,
                     temp=1.0, long=0)[0][0]
        lay = D.runs(model=m, kind="loop", mult=1, prompt=1, temp=1.0,
                     long=0)[0].get("layers", [])
        if al is None or ar is None:
            ax.axis("off")
            continue
        x = np.arange(al.shape[0])
        ax.bar(x, al[:, -1], 0.38, color=MODE_COL["loop"], label="closed")
        ax.bar(x + 0.38, ar[:, -1], 0.38, color=MODE_COL["replay_loop"], label="replay")
        ax.set_xticks(x + 0.19)
        ax.set_xticklabels(lay[:al.shape[0]] if lay else x, fontsize=7)
        ax.set_title(NAME[m], fontsize=9.5)
        ax.set_yscale("log")
    for ax in axes[len(models):]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.suptitle("layer-resolved response at the last token", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "layer_ratio.png")


def _cos_rows(a, b):
    n = min(len(a), len(b))
    a = np.asarray(a[:n], float)
    b = np.asarray(b[:n], float)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(all="ignore"):
        c = (a * b).sum(1) / np.where(den > 0, den, np.nan)
    return float(np.nanmedian(c))


def fig_ref_cos(D):
    rows = []
    for m in MODELS:
        vals = {}
        for label, mult in [("loop_replay_loop", 1), ("loop_replay_ar", 4)]:
            ms = _pairs(D, label, model=m, mult=mult, temp=1.0, prompt=1, long=0)
            cs = [float(D.arr(pm, "ref_cos")) for pm in ms
                  if D.arr(pm, "ref_cos") is not None]
            if cs:
                vals[label] = float(np.median(cs))
        if vals:
            rows.append((m, vals))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(12.6, 4.6))
    x = np.arange(len(rows))
    mat = np.full((len(rows), 2), np.nan)
    for i, (m, v) in enumerate(rows):
        mat[i, 0] = v.get("loop_replay_loop", np.nan)
        mat[i, 1] = v.get("loop_replay_ar", np.nan)
    ax.bar(x - 0.18, mat[:, 0], 0.36, color=MODE_COL["replay_loop"],
           label="matched replay (feeds the loop orbit)")
    ax.bar(x + 0.18, mat[:, 1], 0.36, color=MODE_COL["replay_ar"],
           label="AR-orbit replay (feeds the AR orbit)")
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[m] for m, _ in rows], rotation=30, ha="right")
    ax.set_ylabel("median $\\cos(e^\\mathrm{ref}_t)$ with the closed-loop orbit")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("what the replay control actually feeds", loc="left")
    save(fig, "ref_cos.png")


def fig_Lend_violin(D):
    models = [m for m in MODELS
              if _pairs(D, "loop_replay_loop", model=m, mult=4)
              and _pairs(D, "loop_replay_ar", model=m, mult=4)]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(13.0, 4.8))
    pos = np.arange(len(models))
    data_a, data_b = [], []
    for m in models:
        ca = [D.arr(p, "lr_end") for p in _pairs(D, "loop_replay_loop", model=m, mult=4)]
        cb = [D.arr(p, "lr_end") for p in _pairs(D, "loop_replay_ar", model=m, mult=4)]
        ca = [v for c in ca if c is not None for v in np.asarray(c) if np.isfinite(v)]
        cb = [v for c in cb if c is not None for v in np.asarray(c) if np.isfinite(v)]
        data_a.append(ca)
        data_b.append(cb)
    def placeholder(d):
        return d if len(d) > 1 else [np.nan, np.nan]
    v1 = ax.violinplot([placeholder(d) for d in data_a], positions=pos - 0.19,
                      widths=0.34, showextrema=False)
    v2 = ax.violinplot([placeholder(d) for d in data_b], positions=pos + 0.19,
                      widths=0.34, showextrema=False)
    for v, c in [(v1, MODE_COL["replay_loop"]), (v2, MODE_COL["replay_ar"])]:
        for b in v["bodies"]:
            b.set_facecolor(c)
            b.set_alpha(0.65)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels([NAME[m] for m in models], rotation=30, ha="right")
    ax.set_ylabel("per-direction $L(t_\\mathrm{end})$")
    ax.set_title("end-of-run feedback gain per direction, $r=4\\,r_\\mathrm{cal}$",
                 loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=MODE_COL["replay_loop"], label="matched replay"),
                       Patch(color=MODE_COL["replay_ar"], label="AR-orbit replay")],
              fontsize=8)
    save(fig, "Lend_violin.png")


def fig_old_vs_new(D):
    """Old 600-1600 step soft-loop fit vs the new matched-control fit."""
    import json
    import os
    from summary import HERE
    p = os.path.join(HERE, "analysis_update", "pack_loop_core.json")
    if not os.path.exists(p):
        return
    old = json.load(open(p))
    models = [m for m in MODELS if NAME[m] in old]
    newv = []
    for m in models:
        ms = D.pair_fits(_pairs(D, "loop_replay_loop", model=m, mult=1, prompt=1,
                               temp=1.0, long=0))
        vals = [float(D.arr(x, "fit_L")) for x in ms if D.arr(x, "fit_L") is not None]
        newv.append(float(np.nanmedian(vals)) if vals else np.nan)
    oldv = [float(old[NAME[m]].get("L_inf", np.nan)) for m in models]
    fig, ax = plt.subplots(figsize=(13.0, 4.8))
    x = np.arange(len(models))
    ax.bar(x - 0.19, np.maximum(oldv, 1e-3), 0.38, color="#999999",
           label="old campaign (600-1600 steps, 8-128 dirs, unmatched replay)")
    ax.bar(x + 0.19, newv, 0.38, color="#d62728",
           label="this campaign (1600 steps, matched replay)")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 30)
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[m] for m in models], rotation=30, ha="right")
    ax.set_ylabel("$L_\\infty$ (nats)")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("feedback saturation: old vs new matched-control fits", loc="left")
    save(fig, "Linf_old_vs_new.png")


def make_all(D):
    fig_old_vs_new(D)
    fig_ratio_grid(D, 1, "ratio_matched_vs_ar_m1.png",
                   "closed loop vs replay controls")
    fig_ratio_grid(D, 4, "ratio_matched_vs_ar_m4.png",
                   "closed loop vs replay controls")
    fig_ratio_all_m1(D)
    fig_linf_tau_vs_r(D)
    fig_linf_tau_vs_T(D)
    fig_linf_by_prompt(D)
    fig_long3000_ratio(D)
    fig_layer_ratio(D)
    fig_ref_cos(D)
    fig_Lend_violin(D)


