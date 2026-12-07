"""Token-level divergence figures for the phase-2 campaign.

A direction "diverges" when its token stream differs from the in-batch reference
on a majority of a 50-token window (same definition as analysis_update/horizon).
"""
import numpy as np

from summary import (MODELS, MODE_COL, MODE_LABEL, NAME, TAGS, frac_diverged,
                     plt, save, survival)

MODES4 = ["ar", "loop", "replay_loop", "replay_ar"]


def onset(D, tag, kind, prompt=1, temp=None, mult=1, long=0, extra=""):
    if temp is None:
        temp = 0.0 if kind == "ar" else 1.0
    # default: the 1600-token runs; the long-horizon figure asks for long=3000
    a, _ = D.pooled("onset", model=tag, prompt=prompt, kind=kind, temp=temp,
                    mult=mult, long=long, extra=extra)
    return a


def _grid(n, ncol=4, w=16.4, h=10.4):
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, h * nrow / 3))
    axes = np.atleast_1d(axes).ravel()
    return fig, axes


def fig_modes_bar(D):
    modes = MODES4 + ["crn"]
    models = [m for m in MODELS if any(
        onset(D, m, k) is not None for k in modes)]
    frac = np.full((len(models), len(modes)), np.nan)
    n = np.zeros_like(frac, int)
    for i, m in enumerate(models):
        for j, k in enumerate(modes):
            a = onset(D, m, k)
            if a is not None:
                frac[i, j] = frac_diverged(a)
                n[i, j] = len(a)
    fig, ax = plt.subplots(figsize=(15.0, 4.6))
    x = np.arange(len(models))
    w = 0.8 / len(modes)
    for j, k in enumerate(modes):
        ax.bar(x + (j - (len(modes) - 1) / 2) * w, frac[:, j], w,
               color=MODE_COL[k], label=MODE_LABEL[k])
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[m] for m in models], rotation=30, ha="right")
    ax.set_ylabel("fraction of directions diverged")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=len(modes), loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.set_title("prompt 1, T=1 (AR at T=0), r = calibrated radius, 1600 tokens",
                 loc="left", pad=34)
    for i in range(len(models)):
        for j in range(len(modes)):
            if np.isnan(frac[i, j]):
                ax.text(i + (j - (len(modes) - 1) / 2) * w, 0.02, "–",
                        ha="center", fontsize=9, color="#999999")
    save(fig, "div_frac_modes_p1.png")


def fig_survival_grid(D):
    models = [m for m in MODELS if any(
        onset(D, m, k) is not None for k in MODES4)]
    fig, axes = _grid(len(models))
    for ax, m in zip(axes, models):
        for k in MODES4:
            a = onset(D, m, k)
            if a is None:
                continue
            t, S = survival(a)
            sel = np.arange(0, len(t), max(1, len(t) // 250))
            ax.plot(t[sel], S[sel], color=MODE_COL[k], ls="-" if k in ("ar", "loop") else "--",
                    lw=1.4, label=MODE_LABEL[k])
        ax.set_xscale("log")
        ax.set_title(NAME[m], fontsize=9.5)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, which="both")
    for ax in axes[len(models):]:
        ax.axis("off")
    axes[0].set_ylabel("fraction not yet diverged")
    axes[0].legend(fontsize=7.0, loc="lower left")
    fig.supxlabel("generated token $t$", fontsize=11)
    fig.suptitle("survival of the reference token stream, prompt 1", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "div_survival_grid.png")


def _prompt_matrix(D, kind, prompts):
    models = [m for m in MODELS]
    M = np.full((len(models), len(prompts)), np.nan)
    for i, m in enumerate(models):
        for j, p in enumerate(prompts):
            a = onset(D, m, kind, prompt=p)
            if a is not None:
                M[i, j] = frac_diverged(a)
    return M


def fig_prompts(D):
    prompts = sorted({m["prompt"] for m in D.runs() if "pair" not in m})
    prompts = [p for p in prompts if any(
        onset(D, t, k, prompt=p) is not None for t in MODELS for k in ("ar", "loop"))]
    if len(prompts) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    for ax, kind in zip(axes, ["ar", "loop"]):
        M = _prompt_matrix(D, kind, prompts)
        keep = ~np.all(np.isnan(M), 1)
        Mm = M[keep]
        names = [NAME[m] for m, k in zip(MODELS, keep) if k]
        im = ax.imshow(Mm, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(prompts)))
        ax.set_xticklabels(["p%d" % p for p in prompts])
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        for i in range(Mm.shape[0]):
            for j in range(Mm.shape[1]):
                if np.isfinite(Mm[i, j]):
                    ax.text(j, i, "%.2f" % Mm[i, j], ha="center", va="center",
                            fontsize=8, color="white" if Mm[i, j] < 0.5 else "black")
        ax.set_title(MODE_LABEL[kind], fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.8, label="fraction diverged")
    fig.suptitle("prompt generality of divergence (1600 tokens, calibrated r)", fontsize=12)
    save(fig, "div_frac_vs_prompt.png")


def fig_vs_r(D):
    models = [m for m in MODELS if D.has(model=m, kind="ar", mult=1)]
    if not models:
        return
    fig, axes = _grid(len(models), w=16.4, h=10.4)
    mults = [1, 2, 4, 8, 16]
    for ax, m in zip(axes, models):
        for k, temp in [("ar", 0.0), ("loop", 1.0)]:
            ys = []
            for mm in mults:
                a = onset(D, m, k, mult=mm)
                ys.append(frac_diverged(a) if a is not None else np.nan)
            ax.plot(mults, ys, "o-", color=MODE_COL[k], label=MODE_LABEL[k], ms=3.5)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(NAME[m], fontsize=9.5)
        ax.grid(alpha=0.25)
    for ax in axes[len(models):]:
        ax.axis("off")
    axes[0].set_ylabel("fraction diverged")
    axes[0].set_xlabel("$r/r_\\mathrm{cal}$")
    axes[0].legend(fontsize=7.2)
    fig.suptitle("radius dependence of divergence, prompt 1", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "div_frac_vs_r.png")


def fig_vs_T(D):
    models = [m for m in MODELS if D.has(model=m, kind="loop", temp=1.0)]
    Ts = [0.35, 0.5, 1.0, 2.0]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    any_line = False
    for m in models:
        ys = []
        for T in Ts:
            a = onset(D, m, "loop", temp=T)
            ys.append(frac_diverged(a) if a is not None else np.nan)
        if np.all(np.isnan(ys)):
            continue
        any_line = True
        ax.plot(Ts, ys, "o-", label=NAME[m], color=_mcol(NAME[m]), ms=4)
    if not any_line:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ax.set_xlabel("loop temperature $T$")
    ax.set_ylabel("fraction diverged")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("closed-loop divergence vs temperature", loc="left")
    save(fig, "div_frac_vs_T.png")


def _mcol(name):
    from summary import MODEL_COL
    return MODEL_COL.get(name, "gray")


def fig_long3000(D):
    rows = []
    for m in MODELS:
        for k in ("loop", "replay_loop"):
            a = onset(D, m, k, long=3000)
            if a is not None:
                rows.append((m, k, frac_diverged(a), np.median(a[a >= 0]) if (a >= 0).any() else np.nan))
    if not rows:
        return
    models = list(dict.fromkeys(r[0] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    x = np.arange(len(models))
    for j, k in enumerate(("loop", "replay_loop")):
        f = [next((r[2] for r in rows if r[0] == m and r[1] == k), np.nan) for m in models]
        t = [next((r[3] for r in rows if r[0] == m and r[1] == k), np.nan) for m in models]
        axes[0].bar(x + (j - 0.5) * 0.36, f, 0.36, color=MODE_COL[k], label=MODE_LABEL[k])
        axes[1].bar(x + (j - 0.5) * 0.36, t, 0.36, color=MODE_COL[k], label=MODE_LABEL[k])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([NAME[m] for m in models], rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("fraction diverged")
    axes[1].set_ylabel("median onset token")
    axes[0].legend(fontsize=8)
    fig.suptitle("3000-token horizon", fontsize=12)
    save(fig, "div_long3000.png")


def fig_k512(D):
    models = [m for m in MODELS if D.has(model=m, extra="k512")]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for m in models:
        chunks = sorted(D.runs(model=m, extra="k512", kind="ar"), key=lambda x: x["chunk"])
        ons = []
        for c in chunks:
            a = D.arr(c, "onset")
            if a is not None:
                ons.append(np.asarray(a))
        if not ons:
            continue
        K = np.cumsum([len(a) for a in ons])
        f = [frac_diverged(np.concatenate(ons[:i + 1])) for i in range(len(ons))]
        ax.plot(K, f, "o-", label=NAME[m], color=_mcol(NAME[m]), ms=4)
    ax.set_xlabel("number of AR directions")
    ax.set_ylabel("fraction diverged")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("512-direction AR runs: is the fraction censored?", loc="left")
    save(fig, "div_k512.png")


def fig_ar_replay_ladder(D):
    models = [m for m in MODELS if D.has(model=m, kind="replay_ar", mult=4)]
    if not models:
        return
    fig, axes = _grid(len(models), w=16.4, h=10.4)
    mults = [2, 4, 8, 16]
    for ax, m in zip(axes, models):
        for k, temp in [("ar", 0.0), ("replay_ar", 1.0), ("replay_loop", 1.0)]:
            ys = []
            for mm in mults:
                a = onset(D, m, k, mult=mm)
                ys.append(frac_diverged(a) if a is not None else np.nan)
            ax.plot(mults, ys, "o-", color=MODE_COL[k], label=MODE_LABEL[k], ms=3.5)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(NAME[m], fontsize=9.5)
        ax.grid(alpha=0.25)
    for ax in axes[len(models):]:
        ax.axis("off")
    axes[0].legend(fontsize=7.2)
    fig.suptitle("AR vs its fixed-input replay vs matched loop replay, by radius", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "div_ar_replay_ladder.png")


def make_all(D):
    fig_modes_bar(D)
    fig_survival_grid(D)
    fig_prompts(D)
    fig_vs_r(D)
    fig_vs_T(D)
    fig_long3000(D)
    fig_k512(D)
    fig_ar_replay_ladder(D)
