"""Can a fixed-input pass predict when the free run diverges?

replay_ar feeds the AR reference tokens to every perturbed row, so its first
top1 mismatch per direction is a teacher-forced prediction of the free-run flip.
"""
import numpy as np

from summary import MODELS, NAME, plt, resolve, save


def _pair_arrays(D, m):
    """AR run and its fixed-input replay, matched by radius, chunk and seed.

    The replay is launched with --temp 1.0 (temperature is irrelevant in replay
    mode) while the AR run is T=0, so the stored pairs never form; match here.
    """
    out = []
    for a in D.runs(model=m, kind="ar", prompt=1, long=0):
        for b in D.runs(model=m, kind="replay_ar", prompt=1, long=0,
                        mult=a["mult"], chunk=a["chunk"]):
            if b["seed"] != a["seed"]:
                continue
            fa, fb = D.arr(a, "first"), D.arr(b, "first")
            if fa is None or fb is None:
                continue
            n = min(len(fa), len(fb))
            out.append((np.asarray(fa[:n]), np.asarray(fb[:n])))
    if not out:
        return None, None
    return (np.concatenate([o[0] for o in out]),
            np.concatenate([o[1] for o in out]))


def _spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    rx = np.argsort(np.argsort(x[ok]))
    ry = np.argsort(np.argsort(y[ok]))
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def fig_predict(D):
    rows = []
    for m in MODELS:
        a, p = _pair_arrays(D, m)
        if a is None:
            continue
        rows.append((m, a, p))
    if not rows:
        return
    from summary import MODEL_COL
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for m, a, p in rows:
        ax.scatter(np.maximum(p, 1), np.maximum(a, 1), s=7, alpha=0.55,
                   color=MODEL_COL.get(NAME[m], "gray"), label=NAME[m],
                   edgecolors="none")
    lim = [1, max(np.nanmax(np.concatenate([np.maximum(a, 1) for _, a, _ in rows])),
                  np.nanmax(np.concatenate([np.maximum(p, 1) for _, _, p in rows])))]
    ax.plot(lim, lim, "k--", lw=0.8, label="prediction = outcome")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("teacher-forced predicted flip $t$")
    ax.set_ylabel("actual free-run flip $t$")
    ax.legend(fontsize=6.4, ncol=2)
    ax.grid(alpha=0.25, which="both")
    ax.set_title("(a) per-direction prediction", loc="left")

    ax = axes[1]
    acc1, acc0, rho = [], [], []
    for m, a, p in rows:
        ok = (a >= 0) & (p >= 0)
        if ok.sum() == 0:
            acc1.append(np.nan); acc0.append(np.nan); rho.append(np.nan)
            continue
        err = np.abs(a[ok] - p[ok])
        acc1.append(float((err <= 1).mean()))
        acc0.append(float((err == 0).mean()))
        rho.append(_spearman(a[ok], p[ok]))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, acc0, 0.4, color="#4d5560", label="exact")
    ax.bar(x + 0.2, acc1, 0.4, color="#2ca02c", label="$\\pm1$ token")
    ax2 = ax.twinx()
    ax2.plot(x, rho, "o", color="#d62728", ms=4, label="Spearman $\\rho$")
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("Spearman $\\rho$", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[m] for m, _, _ in rows], rotation=30, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("fraction of directions")
    ax.grid(axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="lower right")
    ax.set_title("(b) accuracy of the prediction", loc="left")
    fig.suptitle("teacher-forced prediction of the first token flip", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "tf_predict.png")


def fig_margin(D):
    models = [m for m in MODELS if D.has(model=m, kind="ar", mult=1)]
    if not models:
        return
    ncol = 4
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(16.4, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, m in zip(axes, models):
        mo = D.pooled("m_onset", model=m, kind="ar", prompt=1, temp=0.0, mult=1)[0]
        ma = D.pooled("m_ref", model=m, kind="ar", prompt=1, temp=0.0, mult=1)[0]
        if mo is None or ma is None:
            ax.axis("off")
            continue
        mo = np.asarray(mo)
        mo = mo[np.isfinite(mo) & (mo >= 0)]
        ma = np.asarray(ma)
        ma = ma[ma > 0]
        bins = np.logspace(-4, 2, 40)
        ax.hist(ma, bins=bins, density=True, color="#bbbbbb", label="all reference steps")
        ax.hist(mo, bins=bins, density=True, histtype="step", lw=1.6,
                color="#d62728", label="at divergence")
        ax.set_xscale("log")
        ax.set_title(NAME[m], fontsize=9.5)
        ax.set_yticks([])
        ax.grid(alpha=0.2)
    for ax in axes[len(models):]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.supxlabel("top-2 logit margin of the reference", fontsize=11)
    fig.suptitle("divergence happens at small reference margins", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "margin_at_onset.png")


def make_all(D):
    fig_predict(D)
    fig_margin(D)
