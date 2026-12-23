"""Deep dynamics analyses for the looped-LM campaign.

Focuses on mechanism rather than calibration: growth laws, recurrence-depth
bifurcations, low-dimensional state geometry, local expansion/contraction,
and long-horizon continuation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from chaos_llm.rp.metrics import compute_rqa, pairwise_distance, threshold_matrix  # noqa: E402

TIME_LAST = {
    "dh_lp", "hn_lp", "dh_read", "hn_read", "dh_pass", "hn_pass", "top1_rows",
    "m_rows", "ent_rows", "flips", "fed_ids", "sampled_rows", "exit_pdf_rows", "exit_exp_rows",
}
TIME_FIRST = {"top1_ref", "top2_ref", "m_ref", "ent_ref", "e_ref", "h_ref_read"}
PASS_TIME = {"h_ref_pass", "h_ref_layers"}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 170, "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8,
        "axes.grid": True, "grid.alpha": .18, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def save(fig, path, plt):
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def load_npz(path):
    return np.load(path, allow_pickle=True)


def concat_segments(segments):
    keys = segments[0].files
    out = {}
    for key in keys:
        arrays = [np.asarray(s[key]) for s in segments]
        if key in TIME_LAST:
            out[key] = np.concatenate(arrays, axis=-1)
        elif key in TIME_FIRST:
            out[key] = np.concatenate(arrays, axis=0)
        elif key in PASS_TIME:
            out[key] = np.concatenate(arrays, axis=-2)
        elif all(np.array_equal(a, arrays[0]) for a in arrays[1:]):
            out[key] = arrays[0]
        elif arrays[0].ndim == 0:
            out[key] = arrays[-1]
        else:
            out[key] = np.concatenate(arrays, axis=0)
    return out


def load_run(path):
    p = Path(path)
    if p.is_dir():
        if (p / "softloop.npz").exists():
            return load_npz(p / "softloop.npz")
        segs = sorted(p.glob("seg*/softloop.npz"), key=lambda q: int(q.parent.name[3:]))
        if len(segs) >= 2:
            return concat_segments([load_npz(s) for s in segs])
    return load_npz(p)


def pca(states, n_components=10, basis=None):
    x = np.asarray(states, dtype=np.float64)
    if basis is None:
        mean = x.mean(axis=0, keepdims=True)
        xc = x - mean
        k = min(n_components, min(xc.shape))
        if xc.shape[0] <= xc.shape[1] and xc.shape[0] > k + 12:
            rng = np.random.default_rng(0)
            omega = rng.standard_normal((xc.shape[1], k + 12))
            y = xc @ omega
            for _ in range(2):
                q, _ = np.linalg.qr(y, mode="reduced")
                y = xc @ (xc.T @ q)
            q, _ = np.linalg.qr(y, mode="reduced")
            _, _, vt = np.linalg.svd(q.T @ xc, full_matrices=False)
            vt = vt[:k]
        else:
            _, _, vt = np.linalg.svd(xc, full_matrices=False)
            vt = vt[:k]
    else:
        mean, vt = basis
    return (x - mean) @ vt.T, (mean, vt)


def participation_ratio(states):
    x = np.asarray(states, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    if x.shape[0] < x.shape[1]:
        eig = np.linalg.eigvalsh(x @ x.T)
    else:
        eig = np.linalg.svd(x, compute_uv=False) ** 2
    eig = eig[eig > 0]
    return float(eig.sum() ** 2 / np.sum(eig ** 2)) if eig.size else float("nan")


def period_score(tokens, max_period=64):
    tokens = np.asarray(tokens)
    n = len(tokens)
    tail = tokens[n // 2:]
    best = (0.0, 0)
    for p in range(1, min(max_period, n // 4) + 1):
        score = float(np.mean(tail[p:] == tail[:-p]))
        if score > best[0]:
            best = (score, p)
    return best


def response_curve(z):
    dh = np.asarray(z["dh_read"], dtype=np.float64)
    med = np.median(dh, axis=0)
    return med / max(med[0], 1e-30)


def powerlaw_fit(t, a, min_a=2.0, max_frac=.7):
    t = np.asarray(t, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    ok = (t >= 5) & (a >= min_a) & (a <= max_frac * np.nanmax(a))
    ok &= np.isfinite(a) & (a > 0)
    if ok.sum() < 8:
        return dict(alpha=float("nan"), log_intercept=float("nan"), r2=float("nan"), n=0, t_max=0)
    x = np.log(t[ok]); y = np.log(a[ok])
    # Fit binned medians in log-space so token-level spikes do not dominate.
    bins = np.unique(np.quantile(x, np.linspace(0, 1, min(24, len(x)))))
    bx, by, bw = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (x >= lo) & (x <= hi)
        if sel.sum() >= 2:
            bx.append(np.median(x[sel])); by.append(np.median(y[sel])); bw.append(sel.sum())
    if len(bx) >= 5:
        x = np.asarray(bx); y = np.asarray(by); weights = np.asarray(bw)
        slope, intercept = np.polyfit(x, y, 1, w=weights)
    else:
        weights = None
        slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    r2 = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)
    return dict(alpha=float(slope), log_intercept=float(intercept), r2=float(r2),
                n=int(ok.sum()), t_max=int(t[ok].max()))


def local_map_singular_values(states, lag=1, dim=6, k=40, ridge=1e-5):
    proj, _ = pca(states, dim)
    n = len(proj)
    if n - lag < 5 * dim:
        return np.empty((0, dim))
    x = proj[:-lag]
    y = proj[lag:]
    tree = cKDTree(x)
    k = min(k, len(x) - 1)
    _, idx = tree.query(x, k=k)
    vals = []
    for i in range(len(x)):
        neigh = idx[i]
        xx = x[neigh]; yy = y[neigh]
        xx = xx - xx.mean(axis=0, keepdims=True)
        yy = yy - yy.mean(axis=0, keepdims=True)
        gram = xx.T @ xx + ridge * np.eye(dim)
        a = np.linalg.solve(gram, xx.T @ yy)
        vals.append(np.linalg.svd(a, compute_uv=False))
    return np.asarray(vals)


def recurrence(states, target_rr=.03):
    d = pairwise_distance(np.asarray(states, dtype=np.float32), metric="cosine")
    r, _ = threshold_matrix(d, target_rr=target_rr, method="quantile", theiler=1)
    q = compute_rqa(r, theiler=1)
    return r, q


def run_metrics(z):
    states = np.asarray(z["h_ref_read"], dtype=np.float64)
    proj, _ = pca(states, 10)
    speed = np.linalg.norm(np.diff(proj[:, :3], axis=0), axis=1)
    path_len = float(speed.sum())
    net_disp = float(np.linalg.norm(proj[-1, :3] - proj[0, :3]))
    closure = net_disp / max(path_len, 1e-30)
    period, p = period_score(z["top1_ref"])
    a = response_curve(z)
    fit = powerlaw_fit(np.arange(1, len(a) + 1), a)
    return {
        "n": len(states), "period": p, "period_score": period,
        "unique_frac": float(np.unique(z["top1_ref"]).size / len(z["top1_ref"])),
        "entropy_mean": float(np.mean(z["ent_ref"])),
        "entropy_end": float(np.mean(z["ent_ref"][-max(10, len(states)//10):])),
        "margin_mean": float(np.mean(z["m_ref"])),
        "state_norm_median": float(np.median(np.linalg.norm(states, axis=1))),
        "state_norm_end": float(np.median(np.linalg.norm(states[-max(10, len(states)//10):], axis=1))),
        "speed_median": float(np.median(speed)), "speed_q90": float(np.quantile(speed, .9)),
        "closure_ratio": closure, "path_length": path_len, "net_displacement": net_disp,
        "pca_pr": participation_ratio(states),
        "pca2_var": float(np.var(proj[:, :2], axis=0).sum() / max(np.var(proj, axis=0).sum(), 1e-30)),
        "power_alpha": fit["alpha"], "power_r2": fit["r2"], "power_tmax": fit["t_max"],
    }


def discover_deep_runs(root):
    runs = []
    for tag in ("ouro14_fp32", "ouro26_fp32", "huginn_fp32"):
        for R in range(1, 17):
            for mode in ("ar", "loop"):
                p = root / "dense_R" / tag / "r0.001" / f"R{R}" / mode / "softloop.npz"
                if tag == "huginn_fp32":
                    p = root / "dense_R" / tag / "r0.1" / f"R{R}" / mode / "softloop.npz"
                if p.exists():
                    runs.append((tag, R, mode, p))
    return runs


def figure_powerlaws(root, out, plt):
    specs = [
        ("ouro14_fp32", "ultrafine_r/r3e-10", "Ouro-1.4B"),
        ("ouro26_fp32", "ultrafine_r/r3e-10", "Ouro-2.6B"),
        ("huginn_fp32", "ultrafine_r/r1e-08", "Huginn-0125"),
        ("sensenova_fp32", "fine_r/r0.001", "SenseNova-Loop-9B"),
        ("inkling_fp32", "fine_r/r0.001", "Inkling trained"),
        ("inkling_base_fp32", "fine_r/r0.001", "Inkling Base"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8))
    rows = []
    for ax, (tag, sub, model_label) in zip(axes.ravel(), specs):
        for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
            p = root / tag / "p0" / sub / mode / "softloop.npz"
            long = root / "long_inkling" / tag / "r0.001" / mode
            if long.exists():
                z = load_run(long)
            elif p.exists():
                z = load_npz(p)
            else:
                continue
            a = response_curve(z); t = np.arange(1, len(a) + 1)
            fit = powerlaw_fit(t, a)
            label = mode.upper()
            if mode == "loop" and not tag.startswith("inkling") and np.isfinite(fit["alpha"]) and fit["alpha"] > 0:
                label += f" α={fit['alpha']:.2f}"
            ax.loglog(t, a, color=color, lw=.7, alpha=.25)
            ax.loglog(t, median_filter(a, size=31, mode="nearest"), color=color, lw=1.7, label=label)
            rows.append(dict(tag=tag, mode=mode, **fit))
        ax.axhline(1, color="0.55", lw=.8, ls="--")
        ax.set_xlabel("generated-token step t"); ax.set_ylabel("a(t) = dh(t)/dh(1)")
        ax.set_title(model_label); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Pre-saturation response growth and power-law fits", y=.995)
    save(fig, out / "deep_powerlaws.png", plt)
    return rows


def figure_phase_R(root, out, plt):
    specs = [
        ("ouro14_fp32", .001, [1, 2, 4, 8], "Ouro-1.4B"),
        ("ouro26_fp32", .001, [1, 2, 4, 8], "Ouro-2.6B"),
        ("huginn_fp32", .1, [2, 4, 8, 16], "Huginn-0125"),
    ]
    figs = []
    for tag, r, Rs, label in specs:
        runs = {}
        pool = []
        for R in Rs:
            for mode in ("ar", "loop"):
                dense = root / "dense_R" / tag / f"r{r:g}" / f"R{R}" / mode / "softloop.npz"
                old = root / tag / "p0" / "rR" / f"r{r:g}" / f"R{R}" / mode / "softloop.npz"
                p = dense if dense.exists() else old
                if p.exists():
                    z = load_npz(p); runs[(R, mode)] = z
                    pool.append(np.asarray(z["h_ref_read"], dtype=np.float64))
        if not runs:
            continue
        pooled = np.concatenate(pool, axis=0)
        _, basis = pca(pooled, 10)
        lim = np.zeros(2)
        projs = {}
        for key, z in runs.items():
            proj, _ = pca(z["h_ref_read"], 10, basis=basis)
            projs[key] = proj
            lim = np.maximum(lim, np.quantile(np.abs(proj[:, :2]), .995, axis=0))
        lim = np.maximum(lim * 1.08, 1e-6)
        fig, axes = plt.subplots(2, len(Rs), figsize=(4.0 * len(Rs), 7.2), sharex="col", sharey="row")
        for i, mode in enumerate(("ar", "loop")):
            for j, R in enumerate(Rs):
                ax = axes[i, j]
                if (R, mode) not in runs:
                    ax.axis("off"); continue
                z = runs[(R, mode)]; proj = projs[(R, mode)]
                t = np.arange(len(proj))
                ax.plot(proj[:, 0], proj[:, 1], color="0.75", lw=.55, alpha=.7)
                sc = ax.scatter(proj[:, 0], proj[:, 1], c=t, s=7, cmap="viridis", alpha=.85)
                stride = max(1, len(proj) // 18)
                ax.quiver(proj[:-stride, 0], proj[:-stride, 1],
                          proj[stride:, 0] - proj[:-stride, 0],
                          proj[stride:, 1] - proj[:-stride, 1],
                          angles="xy", scale_units="xy", scale=1, width=.0025,
                          color="black", alpha=.45)
                speed = np.median(np.linalg.norm(np.diff(proj[:, :2], axis=0), axis=1))
                period, p = period_score(z["top1_ref"])
                ax.set_title(f"R={R}  speed={speed:.2g}\nperiod={p} ({period:.2f})", fontsize=8.5)
                ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1])
                ax.set_aspect("equal", adjustable="box")
                if i == 1:
                    ax.set_xlabel("PC1 (pooled basis)")
                if j == 0:
                    ax.set_ylabel(f"{mode.upper()}\nPC2")
        fig.suptitle(f"{label}: AR versus LOOP state geometry across recurrence depth", y=.995)
        fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=.015, pad=.02, label="token step t")
        save(fig, out / f"deep_phase_{tag}.png", plt)
        figs.append(tag)
    return figs


def collect_R_metrics(root):
    specs = [
        ("ouro14_fp32", .001, "Ouro-1.4B"),
        ("ouro26_fp32", .001, "Ouro-2.6B"),
        ("huginn_fp32", .1, "Huginn-0125"),
    ]
    all_rows = []
    for tag, r, label in specs:
        runs = []
        for R in range(1, 17):
            for mode in ("ar", "loop"):
                dense = root / "dense_R" / tag / f"r{r:g}" / f"R{R}" / mode / "softloop.npz"
                old = root / tag / "p0" / "rR" / f"r{r:g}" / f"R{R}" / mode / "softloop.npz"
                p = dense if dense.exists() else old
                if p.exists():
                    runs.append((R, mode, p))
        if not runs:
            continue
        pool = np.concatenate([np.asarray(load_npz(p)["h_ref_read"], dtype=np.float64) for _, _, p in runs], axis=0)
        _, basis = pca(pool, 10)
        for R, mode, p in runs:
            z = load_npz(p)
            m = run_metrics(z)
            fl = np.asarray(z["flips"], dtype=bool)
            if fl.shape[1] >= 50:
                c = np.concatenate([np.zeros((fl.shape[0], 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
                m["win_frac"] = float(np.mean((c[:, 50:] - c[:, :-50] >= 25).any(axis=1)))
            else:
                m["win_frac"] = float(fl.any(axis=1).mean())
            m["amp"] = float(response_curve(z)[-1])
            proj, _ = pca(z["h_ref_read"], 10, basis=basis)
            speed = np.linalg.norm(np.diff(proj[:, :3], axis=0), axis=1)
            m["closure_ratio"] = float(np.linalg.norm(proj[-1, :3] - proj[0, :3]) / max(speed.sum(), 1e-30))
            m.update(tag=tag, label=label, r=r, R=R, mode=mode, path=str(p))
            all_rows.append(m)
    return all_rows


def figure_R_metrics(rows, out, plt):
    tags = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32"]
    labels = {"ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, tag in zip(axes, tags):
        for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
            sub = sorted([r for r in rows if r["tag"] == tag and r["mode"] == mode], key=lambda x: x["R"])
            if not sub:
                continue
            ax.plot([r["R"] for r in sub], [r["period_score"] for r in sub], marker="o", ms=4, lw=1.5, color=color, label=mode.upper())
        ax.set_ylim(-.03, 1.03); ax.set_xlabel("recurrence depth R"); ax.set_ylabel("token-period match score")
        ax.set_title(labels[tag]); ax.legend(frameon=False)
    fig.suptitle("Recurrence depth drives convergence onto periodic token attractors", y=.995)
    save(fig, out / "deep_R_period.png", plt)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for j, tag in enumerate(tags):
        for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
            sub = sorted([r for r in rows if r["tag"] == tag and r["mode"] == mode], key=lambda x: x["R"])
            if not sub:
                continue
            axes[j].plot([r["R"] for r in sub], [r["win_frac"] for r in sub], marker="o", ms=4, lw=1.5, color=color, label=f"{mode.upper()} tokens")
            axes[j].plot([r["R"] for r in sub], [r["amp"] for r in sub], marker="s", ms=3.5, lw=1.2, ls="--", color=color, alpha=.65, label=f"{mode.upper()} state amp")
        axes[j].set_xlabel("recurrence depth R"); axes[j].set_ylabel("fraction or amplification")
        axes[j].set_yscale("log"); axes[j].axhline(1, color="0.4", ls=":", lw=.8)
        axes[j].set_title(labels[tag]); axes[j].legend(frameon=False, fontsize=6.8, ncol=2)
    fig.suptitle("Token divergence and hidden-state amplification can dissociate across R", y=.995)
    save(fig, out / "deep_R_token_vs_state.png", plt)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, tag in zip(axes, tags):
        for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
            sub = sorted([r for r in rows if r["tag"] == tag and r["mode"] == mode], key=lambda x: x["R"])
            if sub:
                ax.plot([r["R"] for r in sub], [r["closure_ratio"] for r in sub], marker="o", ms=4, lw=1.5, color=color, label=mode.upper())
        ax.set_xlabel("recurrence depth R"); ax.set_ylabel("net displacement / path length")
        ax.set_title(labels[tag]); ax.legend(frameon=False)
    fig.suptitle("Trajectory closure in a common PCA basis", y=.995)
    save(fig, out / "deep_R_closure.png", plt)


def figure_layer_pass(root, out, plt):
    tags = [("inkling_bf16", "Inkling trained"), ("inkling_base_bf16", "Inkling Base")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    for i, (tag, label) in enumerate(tags):
        p = root / tag / "p0" / "match" / "r30" / "R3" / "p0" / "loop" / "softloop.npz"
        if not p.exists():
            continue
        z = load_npz(p)
        dh = np.median(np.asarray(z["dh_lp"], dtype=np.float64)[:, :, :, 0], axis=0)  # layer, pass
        layers = np.asarray(z["layers"])
        for pass_idx in range(dh.shape[1]):
            axes[i, 0].plot(layers, dh[:, pass_idx], marker="o", ms=3, lw=1.4, label=f"pass {pass_idx+1}")
            if pass_idx:
                gain = dh[:, pass_idx] / np.maximum(dh[:, pass_idx-1], 1e-12)
                axes[i, 1].plot(layers, gain, marker="o", ms=3, lw=1.4, label=f"pass {pass_idx+1}/{pass_idx}")
        axes[i, 0].set_yscale("log"); axes[i, 0].set_xlabel("physical layer"); axes[i, 0].set_ylabel("median dh at token 1")
        axes[i, 1].axhline(1, color="0.4", ls="--", lw=.8)
        axes[i, 1].set_yscale("log"); axes[i, 1].set_xlabel("physical layer"); axes[i, 1].set_ylabel("pass-to-pass gain")
        axes[i, 0].set_title(f"{label}: response by layer and pass")
        axes[i, 1].set_title(f"{label}: incremental loop gain")
        axes[i, 0].legend(frameon=False, fontsize=7); axes[i, 1].legend(frameon=False, fontsize=7)
    fig.suptitle("Where recurrence amplifies the prompt perturbation", y=.995)
    save(fig, out / "deep_layer_pass.png", plt)


def figure_long_inkling(root, out, plt):
    specs = [
        ("inkling_fp32", "ar", "trained AR", "#1f77b4", "-"),
        ("inkling_fp32", "loop", "trained LOOP", "#1f77b4", "--"),
        ("inkling_base_fp32", "ar", "Base AR", "#d62728", "-"),
        ("inkling_base_fp32", "loop", "Base LOOP", "#d62728", "--"),
    ]
    runs = {}
    for tag, mode, label, color, ls in specs:
        p = root / "long_inkling" / tag / "r0.001" / mode
        if p.exists():
            runs[(tag, mode)] = load_run(p)
    if not runs:
        return []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    rows = []
    for tag, mode, label, color, ls in specs:
        if (tag, mode) not in runs:
            continue
        z = runs[(tag, mode)]; a = response_curve(z); t = np.arange(1, len(a) + 1)
        ent = np.asarray(z["ent_ref"], dtype=np.float64)
        states = np.asarray(z["h_ref_read"], dtype=np.float64)
        norm = np.linalg.norm(states, axis=1)
        axes[0, 0].loglog(t, a, color=color, ls=ls, lw=.7, alpha=.25)
        axes[0, 0].loglog(t, median_filter(a, size=51, mode="nearest"), color=color, ls=ls, lw=1.8, label=label)
        axes[0, 1].semilogx(t, ent, color=color, ls=ls, lw=.6, alpha=.2)
        axes[0, 1].semilogx(t, median_filter(ent, size=51, mode="nearest"), color=color, ls=ls, lw=1.5, label=label)
        axes[1, 0].semilogx(t, norm / max(np.median(norm[:50]), 1e-30), color=color, ls=ls, lw=.6, alpha=.2)
        axes[1, 0].semilogx(t, median_filter(norm / max(np.median(norm[:50]), 1e-30), size=51, mode="nearest"), color=color, ls=ls, lw=1.5, label=label)
        slopes = []
        for lo, hi in ((1, 800), (800, 1600), (1600, 3200)):
            ok = (t >= lo) & (t <= hi) & (a > 0)
            slopes.append(float(np.polyfit(np.log(t[ok]), np.log(a[ok]), 1)[0]) if ok.sum() > 5 else float("nan"))
        period, p = period_score(z["top1_ref"])
        changes = np.flatnonzero(np.asarray(z["top1_ref"])[1:] != np.asarray(z["top1_ref"])[:-1]) + 1
        last_change = int(changes[-1]) if len(changes) else -1
        rows.append(dict(tag=tag, mode=mode, n=len(t), slope_1_800=slopes[0], slope_800_1600=slopes[1],
                         slope_1600_3200=slopes[2], period=p, period_score=period,
                         a_800=float(a[min(799, len(a)-1)]), a_1600=float(a[min(1599, len(a)-1)]), a_3200=float(a[-1]),
                         last_token_change=last_change, constant_suffix=len(t)-last_change-1,
                         unique_frac=float(np.unique(z["top1_ref"]).size / len(t)),
                         entropy_end=float(np.mean(ent[-200:])), response_end=float(a[-1])))
    axes[0, 0].axhline(1, color="0.45", ls="--", lw=.8)
    axes[0, 0].axvline(800, color="0.65", ls=":", lw=.8)
    axes[0, 0].axvline(638, color="#d62728", ls=":", lw=.8)
    axes[0, 0].text(650, 1.3, "trained LOOP\ntoken fixes", color="#d62728", fontsize=7)
    axes[0, 0].set_xlabel("generated-token step t"); axes[0, 0].set_ylabel("a(t) = dh(t)/dh(1)")
    axes[0, 0].set_title("Continued normalized response"); axes[0, 0].legend(frameon=False, fontsize=7)
    axes[0, 1].set_xlabel("generated-token step t"); axes[0, 1].set_ylabel("reference token entropy")
    axes[0, 1].set_title("Token uncertainty over 3,200 steps")
    axes[1, 0].set_xlabel("generated-token step t"); axes[1, 0].set_ylabel("state norm / early median")
    axes[1, 0].set_title("Reference state norm")
    # Common PCA basis for the two LOOP trajectories.
    loop_runs = [runs[k] for k in (("inkling_fp32", "loop"), ("inkling_base_fp32", "loop")) if k in runs]
    if loop_runs:
        pool = np.concatenate([np.asarray(z["h_ref_read"], dtype=np.float64) for z in loop_runs], axis=0)
        _, basis = pca(pool, 10)
        for tag, mode, label, color, ls in specs:
            if mode != "loop" or (tag, mode) not in runs:
                continue
            z = runs[(tag, mode)]; proj, _ = pca(z["h_ref_read"], 10, basis=basis)
            stride = max(1, len(proj) // 500)
            sc = axes[1, 1].scatter(proj[::stride, 0], proj[::stride, 1], c=np.arange(len(proj))[::stride], s=6, cmap="viridis", alpha=.65, label=label)
            axes[1, 1].plot(proj[::stride, 0], proj[::stride, 1], color=color, lw=.35, alpha=.25)
            axes[1, 1].scatter(proj[0, 0], proj[0, 1], color="red", s=22, label="start")
            axes[1, 1].scatter(proj[-1, 0], proj[-1, 1], color="black", s=24, marker="x", label="end")
        axes[1, 1].set_xlabel("PC1 (pooled basis)"); axes[1, 1].set_ylabel("PC2")
        axes[1, 1].set_title("Long-horizon LOOP phase portrait"); axes[1, 1].legend(frameon=False, fontsize=7)
    fig.suptitle("Exact cache continuation reveals the fate of slow Inkling divergence", y=.995)
    save(fig, out / "deep_long_inkling.png", plt)
    return rows


def figure_temp_geometry(root, out, plt):
    rows = []
    for tag, label in (("ouro14_fp32", "Ouro-1.4B"), ("ouro26_fp32", "Ouro-2.6B")):
        for temp in (0.5, 1.0, 2.0, 4.0):
            for r in (0.001, 0.01):
                p = root / tag / "p0" / "temp_geometry" / f"T{temp:g}" / f"r{r:g}" / "loop" / "softloop.npz"
                if not p.exists():
                    continue
                z = load_npz(p); states = np.asarray(z["h_ref_read"], dtype=np.float64)
                proj, _ = pca(states, 10)
                speed = np.linalg.norm(np.diff(proj[:, :3], axis=0), axis=1)
                period, per = period_score(z["top1_ref"])
                tail_n = max(50, len(states) // 5)
                rows.append(dict(tag=tag, label=label, temp=temp, r=r, n=len(states),
                                 entropy=float(np.mean(z["ent_ref"])), entropy_end=float(np.mean(z["ent_ref"][-tail_n:])),
                                 unique_frac=float(np.unique(z["top1_ref"]).size / len(states)),
                                 unique_end=float(np.unique(z["top1_ref"][-tail_n:]).size / tail_n),
                                 eos_frac_end=float(np.mean(np.asarray(z["top1_ref"])[-tail_n:] == 0)),
                                 margin_norm_end=float(np.median(np.asarray(z["m_ref"])[-tail_n:] / temp)),
                                 period=per, period_score=period, state_norm=float(np.median(np.linalg.norm(states, axis=1))),
                                 speed=float(np.median(speed)), pca_pr=participation_ratio(states)))
    if not rows:
        return []
    fig, axes = plt.subplots(4, 3, figsize=(14, 10.5))
    metrics = [
        ("entropy_end", "end token entropy"),
        ("eos_frac_end", "end EOS-token fraction"),
        ("period_score", "token-period match"),
        ("margin_norm_end", "end margin / T"),
        ("speed", "median PC speed"),
        ("pca_pr", "PCA participation ratio"),
    ]
    for i, tag in enumerate(("ouro14_fp32", "ouro26_fp32")):
        for j, (key, ylabel) in enumerate(metrics):
            ax = axes[2 * i + j // 3, j % 3]
            for r, color in ((0.001, "#1f77b4"), (0.01, "#d62728")):
                sub = sorted([x for x in rows if x["tag"] == tag and x["r"] == r], key=lambda x: x["temp"])
                if not sub:
                    continue
                ax.plot([x["temp"] for x in sub], [x[key] for x in sub], marker="o", ms=4, lw=1.4, color=color, label=f"r={r:g}")
            ax.set_xscale("log"); ax.set_xlabel("feedback temperature T"); ax.set_ylabel(ylabel)
            ax.legend(frameon=False, fontsize=7)
            if j == 0:
                ax.set_title("Ouro-1.4B" if i == 0 else "Ouro-2.6B")
            if key == "margin_norm_end":
                ax.axhline(1, color="0.4", ls="--", lw=.8)
    fig.suptitle("High feedback temperature collapses onto degenerate token fixed points", y=.995)
    save(fig, out / "deep_temp_geometry.png", plt)
    return rows


def figure_return_maps(root, out, plt):
    specs = [
        ("ouro14_fp32", .001, 2, "loop", "Ouro-1.4B R=2 LOOP"),
        ("ouro14_fp32", .001, 8, "loop", "Ouro-1.4B R=8 LOOP"),
        ("huginn_fp32", .1, 8, "loop", "Huginn R=8 LOOP"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.2))
    for j, (tag, r, R, mode, label) in enumerate(specs):
        p = root / tag / "p0" / "rR" / f"r{r:g}" / f"R{R}" / mode / "softloop.npz"
        if not p.exists():
            continue
        z = load_npz(p); states = np.asarray(z["h_ref_read"], dtype=np.float64)
        proj, _ = pca(states, 10)
        x = proj[:, 0]
        for i, lag in enumerate((1, 6)):
            axes[i, j].scatter(x[:-lag], x[lag:], s=8, alpha=.55, color="#1f77b4")
            lim = max(np.max(np.abs(x)) * 1.05, 1e-6)
            axes[i, j].plot([-lim, lim], [-lim, lim], "k--", lw=.8)
            axes[i, j].set_xlim(-lim, lim); axes[i, j].set_ylim(-lim, lim)
            axes[i, j].set_xlabel("PC1(t)"); axes[i, j].set_ylabel(f"PC1(t+{lag})")
            axes[i, j].set_title(f"{label}: return lag {lag}", fontsize=8.5)
        rp, q = recurrence(states)
        axes[2, j].imshow(rp, cmap="binary", interpolation="nearest")
        axes[2, j].set_xticks([]); axes[2, j].set_yticks([])
        axes[2, j].set_xlabel(""); axes[2, j].set_ylabel("")
        axes[2, j].set_title(f"{label}: recurrence\nDET={q['det']:.2f}, LAM={q['lam']:.2f}", fontsize=8.5)
    fig.suptitle("Return maps and recurrence distinguish drift from periodic closure", y=.995)
    save(fig, out / "deep_return_maps.png", plt)


def figure_temp_trained_random(root, out, plt):
    trained = root / "ouro14_fp32" / "p0" / "temp_sweep" / "T2" / "r0.1" / "loop" / "softloop.npz"
    rand_paths = sorted((root / "ouro14_fp32" / "p0" / "rand_init_seed" / "T2" / "r0.1").glob("p*/s*/loop/softloop.npz"))
    if not trained.exists() or not rand_paths:
        return []
    def metrics(z):
        ids = np.asarray(z["top1_ref"]); tail = ids[-100:]
        period, _ = period_score(ids)
        return dict(entropy_end=float(np.mean(z["ent_ref"][-100:])), eos_frac=float(np.mean(tail == 0)),
                    unique_frac=float(np.unique(tail).size / len(tail)), period_score=period)
    tm = metrics(load_npz(trained)); rm = [metrics(load_npz(p)) for p in rand_paths]
    keys = ["entropy_end", "eos_frac", "unique_frac", "period_score"]
    labels = ["end entropy", "end EOS fraction", "end unique-token fraction", "token-period match"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, key, label in zip(axes, keys, labels):
        vals = [tm[key]] + [m[key] for m in rm]
        xpos = np.arange(len(vals))
        ax.bar(xpos, vals, color=["#1f77b4"] + ["#d62728", "#2ca02c", "#9467bd", "#8c564b"][:len(rm)])
        ax.set_xticks(xpos); ax.set_xticklabels(["trained"] + [f"random {i+1}" for i in range(len(rm))], fontsize=7)
        ax.set_ylabel(label)
    fig.suptitle("At T=2, trained weights collapse to EOS while random weights remain diffuse", y=.995)
    save(fig, out / "deep_temp_trained_random.png", plt)
    return [dict(kind="trained", **tm)] + [dict(kind=f"random_{i+1}", **m) for i, m in enumerate(rm)]


def figure_ar_threshold(root, out, plt):
    tags = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32", "sensenova_fp32", "inkling_fp32", "inkling_base_fp32"]
    labels = {"ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125",
              "sensenova_fp32": "SenseNova-Loop-9B", "inkling_fp32": "Inkling trained", "inkling_base_fp32": "Inkling Base"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    for ax, tag in zip(axes.ravel(), tags):
        rr = []
        for phase in ("fine_r", "ultrafine_r"):
            for p in (root / tag / "p0" / phase).glob("r*/ar/softloop.npz"):
                rr.append((float(p.parents[1].name[1:]), load_npz(p)))
        if not rr:
            ax.axis("off"); continue
        radii = np.array(sorted(set(x[0] for x in rr)))
        for H, alpha in zip((50, 100, 200, 400, 800), (.35, .5, .7, .85, 1.0)):
            vals = []
            for r in radii:
                z = next(z for x, z in rr if x == r)
                fl = np.asarray(z["flips"], dtype=bool)[:, :H]
                if fl.shape[1] < 50:
                    win = fl.sum(axis=1) >= max(1, int(.5 * fl.shape[1]))
                else:
                    c = np.concatenate([np.zeros((fl.shape[0], 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
                    win = ((c[:, 50:] - c[:, :-50]) >= 25).any(axis=1)
                vals.append(float(win.mean()))
            ax.plot(radii, vals, marker="o", ms=3, lw=1.3, alpha=alpha, label=f"N_gen={H}")
        ax.set_xscale("log"); ax.set_xlabel("perturbation radius r"); ax.set_ylabel("window-diverged fraction")
        ax.set_title(labels[tag]); ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.suptitle("Greedy AR divergence is a horizon-dependent threshold crossing", y=.995)
    save(fig, out / "deep_ar_threshold.png", plt)


def figure_layer_loc(root, out, plt):
    # Inkling: dense all-layer pass response at two radii.
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    for i, r in enumerate((0.001, 30.0)):
        for j, (tag, label) in enumerate((("inkling_fp32", "trained"), ("inkling_base_fp32", "Base"))):
            ax = axes[i, j]
            p = root / "layer_loc" / tag / f"r{r:g}" / "loop" / "softloop.npz"
            if not p.exists():
                ax.axis("off"); continue
            z = load_npz(p); dh = np.median(np.asarray(z["dh_lp"], dtype=np.float64)[:, :, :, 0], axis=0)
            layers = np.asarray(z["layers"])
            for pass_idx in range(1, dh.shape[1]):
                gain = dh[:, pass_idx] / np.maximum(dh[:, pass_idx-1], 1e-12)
                ax.plot(layers, gain, marker="o", ms=3, lw=1.4, label=f"pass {pass_idx+1}/{pass_idx}")
            ax.axhline(1, color="0.4", ls="--", lw=.8)
            ax.set_yscale("log"); ax.set_xlabel("physical layer"); ax.set_ylabel("median pass-to-pass gain")
            ax.set_title(f"Inkling {label}, r={r:g}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Dense layer localization of Inkling recurrence", y=.995)
    save(fig, out / "deep_layer_loc_inkling.png", plt)

    # Ouro and Huginn: incremental pass gain versus R.
    for tag, label, Rs in (("ouro14_fp32", "Ouro-1.4B", [1, 2, 4, 8]),
                            ("ouro26_fp32", "Ouro-2.6B", [1, 2, 4, 8]),
                            ("huginn_fp32", "Huginn-0125", [1, 2, 4, 8])):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, mode in zip(axes, ("ar", "loop")):
            for R, color in zip(Rs, ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")):
                p = root / "layer_loc" / tag / f"R{R}" / mode / "softloop.npz"
                if not p.exists():
                    continue
                z = load_npz(p); dh = np.median(np.asarray(z["dh_lp"], dtype=np.float64)[:, :, :, 0], axis=0)
                layers = np.asarray(z["layers"])
                if dh.shape[1] < 2:
                    continue
                gains = np.stack([dh[:, p] / np.maximum(dh[:, p-1], 1e-12) for p in range(1, dh.shape[1])], axis=0)
                med = np.median(gains, axis=0)
                q25 = np.quantile(gains, .25, axis=0); q75 = np.quantile(gains, .75, axis=0)
                ax.plot(layers, med, marker="o", ms=3, lw=1.5, color=color, label=f"R={R}")
                ax.fill_between(layers, q25, q75, color=color, alpha=.12)
            ax.axhline(1, color="0.4", ls="--", lw=.8)
            ax.set_yscale("log"); ax.set_xlabel("physical layer"); ax.set_ylabel("median pass-to-pass gain")
            ax.set_title(f"{label} — {mode.upper()}"); ax.legend(frameon=False, fontsize=6.5, ncol=2)
        fig.suptitle(f"{label}: recurrence-depth gain by layer", y=.995)
        save(fig, out / f"deep_layer_loc_{tag}.png", plt)


def collect_R8_prompts(root):
    rows = []
    for tag in ("ouro14_fp32", "ouro26_fp32"):
        for pi in range(5):
            for mode in ("ar", "loop"):
                candidates = [
                    root / "dense_R_prompts_retry" / tag / "R8" / f"p{pi}" / mode / "softloop.npz",
                    root / "dense_R_prompts" / tag / "R8" / f"p{pi}" / mode / "softloop.npz",
                    root / "dense_R" / tag / "r0.001" / "R8" / mode / "softloop.npz" if pi == 0 else None,
                ]
                p = next((q for q in candidates if q is not None and q.exists()), None)
                if p is None:
                    continue
                z = load_npz(p); fl = np.asarray(z["flips"], dtype=bool)
                if fl.shape[1] >= 50:
                    c = np.concatenate([np.zeros((fl.shape[0], 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
                    win = float(np.mean((c[:, 50:] - c[:, :-50] >= 25).any(axis=1)))
                else:
                    win = float(fl.any(axis=1).mean())
                period, per = period_score(z["top1_ref"])
                rows.append(dict(tag=tag, prompt=pi, mode=mode, win=win, amp=float(response_curve(z)[-1]),
                                 period=per, period_score=period, n=fl.shape[1], path=str(p)))
    return rows


def figure_trained_base_geometry(root, out, plt):
    specs = [("inkling_bf16", "Inkling trained", "#1f77b4"), ("inkling_base_bf16", "Inkling Base", "#d62728")]
    runs = {}
    for tag, label, color in specs:
        p = root / tag / "p0" / "match" / "r30" / "R3" / "p0" / "loop" / "softloop.npz"
        if p.exists():
            runs[tag] = load_npz(p)
    if len(runs) < 2:
        return []
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    pool = np.concatenate([np.asarray(z["h_ref_read"], dtype=np.float64) for z in runs.values()], axis=0)
    _, basis = pca(pool, 10)
    rows = []
    for tag, label, color in specs:
        z = runs[tag]; a = response_curve(z); t = np.arange(1, len(a)+1)
        axes[0, 0].semilogx(t, a, color=color, lw=1.6, label=label)
        axes[0, 1].semilogx(t, z["ent_ref"], color=color, lw=1.0, alpha=.7, label=label)
        proj, _ = pca(z["h_ref_read"], 10, basis=basis)
        sc = axes[1, 0].scatter(proj[:, 0], proj[:, 1], c=t, s=7, cmap="viridis", alpha=.65, label=label)
        axes[1, 0].plot(proj[:, 0], proj[:, 1], color=color, lw=.4, alpha=.35)
        speed = np.median(np.linalg.norm(np.diff(proj[:, :3], axis=0), axis=1))
        period, per = period_score(z["top1_ref"])
        rows.append(dict(tag=tag, label=label, pca_pr=participation_ratio(z["h_ref_read"]), speed=speed,
                         unique=int(np.unique(z["top1_ref"]).size), entropy=float(np.mean(z["ent_ref"])),
                         period=per, period_score=period, amp=float(a[-1])))
    axes[0, 0].axhline(1, color="0.4", ls="--", lw=.8)
    axes[0, 0].set_xlabel("generated-token step t"); axes[0, 0].set_ylabel("a(t)")
    axes[0, 0].set_title("Normalized response"); axes[0, 0].legend(frameon=False)
    axes[0, 1].set_xlabel("generated-token step t"); axes[0, 1].set_ylabel("reference token entropy")
    axes[0, 1].set_title("Token uncertainty")
    axes[1, 0].set_xlabel("PC1 (pooled basis)"); axes[1, 0].set_ylabel("PC2")
    axes[1, 0].set_title("State geometry at r=30, R=3"); axes[1, 0].legend(frameon=False)
    fig.colorbar(sc, ax=axes[1, 0], fraction=.046, pad=.02, label="token step t")
    axes[1, 1].axis("off")
    txt = "\n".join([
        f"PCA participation ratio: {rows[0]['pca_pr']:.1f} vs {rows[1]['pca_pr']:.1f}",
        f"median PC speed: {rows[0]['speed']:.2f} vs {rows[1]['speed']:.2f}",
        f"unique tokens: {rows[0]['unique']} vs {rows[1]['unique']}",
        f"period score: {rows[0]['period_score']:.3f} vs {rows[1]['period_score']:.3f}",
        "",
        "values are trained vs Base",
    ])
    axes[1, 1].text(.02, .95, txt, va="top", ha="left", fontsize=9, family="monospace")
    axes[1, 1].set_title("Complementary state and token metrics")
    fig.suptitle("Matched Inkling trained/Base dynamics at r=30, R=3", y=.995)
    save(fig, out / "deep_trained_base_geometry.png", plt)
    return rows


def figure_R_response_curves(root, out, plt):
    specs = [("ouro14_fp32", .001, [1, 2, 4, 8], "Ouro-1.4B"),
             ("ouro26_fp32", .001, [1, 2, 4, 8], "Ouro-2.6B"),
             ("huginn_fp32", .1, [2, 4, 8, 16], "Huginn-0125")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (tag, r, Rs, label) in zip(axes, specs):
        for R, color in zip(Rs, ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")):
            dense = root / "dense_R" / tag / f"r{r:g}" / f"R{R}" / "loop" / "softloop.npz"
            old = root / tag / "p0" / "rR" / f"r{r:g}" / f"R{R}" / "loop" / "softloop.npz"
            p = dense if dense.exists() else old
            if not p.exists():
                continue
            z = load_npz(p); a = response_curve(z); t = np.arange(1, len(a)+1)
            period, per = period_score(z["top1_ref"])
            ax.loglog(t, a, color=color, lw=1.5, label=f"R={R} (period {per})")
        ax.axhline(1, color="0.4", ls="--", lw=.8)
        ax.set_xlabel("generated-token step t"); ax.set_ylabel("a(t)")
        ax.set_title(label); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("LOOP response growth across recurrence depth", y=.995)
    save(fig, out / "deep_R_response_curves.png", plt)


def collect_R_transition(root):
    rows = []
    for R in (6, 7, 8, 9):
        for mode in ("ar", "loop"):
            z = transition_run(root, R, mode)
            if z is None:
                continue
            fl = np.asarray(z["flips"], dtype=bool)
            if fl.shape[1] >= 50:
                c = np.concatenate([np.zeros((fl.shape[0], 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
                win = float(np.mean((c[:, 50:] - c[:, :-50] >= 25).any(axis=1)))
            else:
                win = float(fl.any(axis=1).mean())
            period, per = period_score(z["top1_ref"])
            rows.append(dict(R=R, mode=mode, n=fl.shape[1], win=win, amp=float(response_curve(z)[-1]),
                             period=per, period_score=period, path=f"R={R}/{mode}"))
    return rows


def figure_temp_switch(root, out, plt):
    specs = [("T1_to_T2", "T: 1 → 2", "#d62728"), ("T2_to_T1", "T: 2 → 1", "#1f77b4")]
    runs = {}
    for key, label, color in specs:
        p = root / "temp_switch" / "ouro14_fp32" / key
        if p.exists():
            runs[key] = load_run(p)
    if not runs:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    rows = []
    for key, label, color in specs:
        if key not in runs:
            continue
        z = runs[key]; n = len(z["top1_ref"]); t = np.arange(1, n+1)
        ent = median_filter(np.asarray(z["ent_ref"], dtype=float), size=31, mode="nearest")
        eos = np.asarray(z["top1_ref"]) == 0
        eos_smooth = np.convolve(eos.astype(float), np.ones(51)/51, mode="same")
        a = median_filter(response_curve(z), size=31, mode="nearest")
        axes[0].semilogx(t, ent, color=color, lw=1.5, label=label)
        axes[1].semilogx(t, eos_smooth, color=color, lw=1.5, label=label)
        axes[2].semilogx(t, a, color=color, lw=1.5, label=label)
        switch = n // 2
        rows.append(dict(switch=key, n=n, entropy_before=float(np.mean(z["ent_ref"][switch-100:switch])),
                         entropy_after=float(np.mean(z["ent_ref"][switch:switch+100])),
                         eos_before=float(np.mean(eos[switch-100:switch])), eos_after=float(np.mean(eos[switch:switch+100])),
                         response_before=float(a[switch-1]), response_after=float(a[-1])))
    for ax in axes:
        ax.axvline(600, color="0.4", ls="--", lw=.8)
    axes[0].set_ylabel("token entropy"); axes[0].set_title("Predictive uncertainty")
    axes[1].set_ylabel("EOS fraction (51-step mean)"); axes[1].set_title("EOS collapse")
    axes[2].axhline(1, color="0.4", ls=":", lw=.8); axes[2].set_yscale("log")
    axes[2].set_ylabel("a(t)"); axes[2].set_title("Hidden-state response")
    for ax in axes:
        ax.set_xlabel("generated-token step t"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Causal temperature switches at step 600", y=.995)
    save(fig, out / "deep_temp_switch.png", plt)
    return rows


def figure_perturbation_subspace(root, out, plt):
    rows = []
    for R in (1, 2, 3, 4, 5, 6, 7, 8):
        for mode in ("ar", "loop"):
            p = root / "all_rows" / "ouro14_fp32" / f"R{R}" / mode / "softloop.npz"
            if not p.exists():
                continue
            z = load_npz(p); h = np.asarray(z["h_rows_read"], dtype=np.float64)
            d = h[1:] - h[0]
            x = d.transpose(1, 0, 2).reshape(d.shape[1], -1)
            _, s, _ = np.linalg.svd(x, full_matrices=False)
            eig = s ** 2
            norms = np.linalg.norm(d, axis=2)
            cos = np.sum(d[:, :-1] * d[:, 1:], axis=2) / np.maximum(norms[:, :-1] * norms[:, 1:], 1e-12)
            rows.append(dict(mode=mode, R=R, pr=float(eig.sum() ** 2 / np.sum(eig ** 2)),
                             top1=float(eig[0] / eig.sum()), align=float(np.nanmedian(cos)),
                             norm_growth=float(np.median(norms[:, -1] / np.maximum(norms[:, 0], 1e-12)))))
    if not rows:
        return []
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, key, ylabel in zip(axes, ("pr", "top1", "align", "norm_growth"),
                               ("PCA participation ratio", "top variance fraction", "median step alignment", "median norm growth")):
        for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
            sub = sorted([r for r in rows if r["mode"] == mode], key=lambda x: x["R"])
            if sub:
                ax.plot([r["R"] for r in sub], [r[key] for r in sub], marker="o", ms=4, lw=1.5, color=color, label=mode.upper())
        ax.set_xlabel("recurrence depth R"); ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(set(r["R"] for r in rows)))
        if key in ("pr", "norm_growth"):
            ax.set_yscale("log")
        if key == "align":
            ax.axhline(0, color="0.4", lw=.8)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Continuous feedback aligns perturbations onto a low-dimensional subspace", y=.995)
    save(fig, out / "deep_perturbation_subspace.png", plt)
    return rows


def figure_inkling_R(root, out, plt):
    specs = [("inkling_fp32", "Inkling trained"), ("inkling_base_fp32", "Inkling Base")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    rows = []
    for i, (tag, label) in enumerate(specs):
        for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
            sub = []
            for R in range(1, 7):
                p = root / "deep_R_inkling" / tag / f"R{R}" / mode / "softloop.npz"
                if not p.exists():
                    continue
                z = load_npz(p); fl = np.asarray(z["flips"], dtype=bool)
                if fl.shape[1] >= 50:
                    c = np.concatenate([np.zeros((fl.shape[0], 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
                    win = float(np.mean((c[:, 50:] - c[:, :-50] >= 25).any(axis=1)))
                else:
                    win = float(fl.any(axis=1).mean())
                period, per = period_score(z["top1_ref"])
                sub.append((R, win, float(response_curve(z)[-1]), period, per))
                rows.append(dict(tag=tag, mode=mode, R=R, win=win, amp=float(response_curve(z)[-1]),
                                 period=per, period_score=period))
            if not sub:
                continue
            Rs = [x[0] for x in sub]
            axes[i, 0].plot(Rs, [x[1] for x in sub], marker="o", ms=4, lw=1.5, color=color, label=mode.upper())
            axes[i, 1].plot(Rs, [x[2] for x in sub], marker="o", ms=4, lw=1.5, color=color, label=mode.upper())
            axes[i, 2].plot(Rs, [x[4] for x in sub], marker="o", ms=4, lw=1.5, color=color, label=mode.upper())
        axes[i, 0].set_ylim(-.03, 1.03); axes[i, 0].set_ylabel("token window divergence")
        axes[i, 1].set_yscale("log"); axes[i, 1].set_ylabel("hidden-state amplification")
        axes[i, 2].set_ylim(-.03, 1.03); axes[i, 2].set_ylabel("token-period match")
        for ax in axes[i]:
            ax.set_xlabel("recurrence depth R"); ax.set_xticks(range(1, 7)); ax.legend(frameon=False, fontsize=7)
        axes[i, 0].set_title(label)
    fig.suptitle("Recurrence-depth control in trained versus Base Inkling", y=.995)
    save(fig, out / "deep_inkling_R.png", plt)
    return rows


def transition_run(root, R, mode):
    candidates = [
        root / "R_transition_800" / "ouro14_fp32" / f"R{R}" / mode / "softloop.npz",
        root / "R_transition_k1" / "ouro14_fp32" / f"R{R}" / mode / "softloop.npz",
        root / "dense_R" / "ouro14_fp32" / "r0.001" / f"R{R}" / mode / "softloop.npz",
    ]
    p = next((q for q in candidates if q.exists()), None)
    if p is None:
        return None
    z = load_npz(p)
    if z["flips"].shape[1] > 800:
        keep = [k for k in z.files if k in TIME_LAST or k in TIME_FIRST or k in PASS_TIME]
        z = {k: (z[k][..., :800] if k in TIME_LAST or k in PASS_TIME else z[k][:800]) if k in keep else z[k] for k in z.files}
    return z


def figure_R_transition(root, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    rows = []
    for ax, mode in zip(axes, ("ar", "loop")):
        for R, color in zip((6, 7, 8, 9), ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")):
            z = transition_run(root, R, mode)
            if z is None:
                continue
            a = response_curve(z); t = np.arange(1, len(a)+1)
            period, per = period_score(z["top1_ref"])
            ax.semilogx(t, a, color=color, lw=1.5, label=f"R={R} (period {per})")
            rows.append(dict(R=R, mode=mode, period=per, period_score=period, amp=float(a[-1]), n=len(a)))
        ax.axhline(1, color="0.4", ls="--", lw=.8)
        ax.set_yscale("log"); ax.set_xlabel("generated-token step t"); ax.set_ylabel("a(t)")
        ax.set_title(f"Ouro-1.4B — {mode.upper()}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Long-horizon recurrence-depth transition at r=.001", y=.995)
    save(fig, out / "deep_R_transition.png", plt)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(REPO / "results" / "looped_expanded"))
    ap.add_argument("--fig-dir", default=str(REPO / "results" / "looped_expanded" / "deep_figures"))
    args = ap.parse_args()
    root = Path(args.runs_root); out = Path(args.fig_dir); out.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()
    rows = figure_powerlaws(root, out, plt)
    figure_ar_threshold(root, out, plt)
    figure_phase_R(root, out, plt)
    rrows = collect_R_metrics(root)
    figure_R_metrics(rrows, out, plt)
    figure_R_response_curves(root, out, plt)
    p8rows = collect_R8_prompts(root)
    trrows = collect_R_transition(root)
    if trrows:
        with open(out / "deep_R_transition.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trrows[0])); w.writeheader(); w.writerows(trrows)
    rt_rows = figure_R_transition(root, out, plt)
    if rt_rows:
        with open(out / "deep_R_transition_k1.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rt_rows[0])); w.writeheader(); w.writerows(rt_rows)
    if p8rows:
        with open(out / "deep_R8_prompts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(p8rows[0])); w.writeheader(); w.writerows(p8rows)
    figure_return_maps(root, out, plt)
    ps_rows = figure_perturbation_subspace(root, out, plt)
    if ps_rows:
        with open(out / "deep_perturbation_subspace.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ps_rows[0])); w.writeheader(); w.writerows(ps_rows)
    figure_layer_pass(root, out, plt)
    figure_layer_loc(root, out, plt)
    tb_rows = figure_trained_base_geometry(root, out, plt)
    if tb_rows:
        with open(out / "deep_trained_base_geometry.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tb_rows[0])); w.writeheader(); w.writerows(tb_rows)
    ir_rows = figure_inkling_R(root, out, plt)
    if ir_rows:
        with open(out / "deep_inkling_R.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ir_rows[0])); w.writeheader(); w.writerows(ir_rows)
    long_rows = figure_long_inkling(root, out, plt)
    temp_rows = figure_temp_geometry(root, out, plt)
    switch_rows = figure_temp_switch(root, out, plt)
    if switch_rows:
        with open(out / "deep_temp_switch.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(switch_rows[0])); w.writeheader(); w.writerows(switch_rows)
    tr_rows = figure_temp_trained_random(root, out, plt)
    if tr_rows:
        with open(out / "deep_temp_trained_random.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tr_rows[0])); w.writeheader(); w.writerows(tr_rows)
    if long_rows:
        with open(out / "deep_long_inkling.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)
    if temp_rows:
        with open(out / "deep_temp_geometry.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(temp_rows[0])); w.writeheader(); w.writerows(temp_rows)
    if rrows:
        with open(out / "deep_R_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rrows[0])); w.writeheader(); w.writerows(rrows)
    with open(out / "powerlaw_fits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
