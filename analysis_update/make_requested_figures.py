"""Generate all requested figure updates and additional variations into update_figures/.

Produces:
  - pack_loop_feedback.png (panel (b) only)
  - pack_loop_sampling_modes_t600.png (truncated at t=600, lin-log)
  - pack_loop_sampling_modes_t600_loglog.png (truncated at t=600, log-log)
  - pack_loop_ratio_per_model_linlin.png (3x4 grid, a_closed/a_replay with IQR bands, lin-lin)
  - pack_loop_ratio_per_model_linlog.png (3x4 grid, a_closed/a_replay with IQR bands, lin-log)
  - pack_loop_ratio_all_linlin.png (single plot all models, a_closed/a_replay with IQR bands, lin-lin)
  - pack_loop_ratio_all_linlog.png (single plot all models, a_closed/a_replay with IQR bands, lin-log)
  - pack_loop_selfreg.png (with log x-axis)
"""
import os
import sys
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE, soft_runs
from looputil import TAGS, gather
from style import plt, save

# ---------------------------------------------------------------- 1. pack_loop_feedback.png (panel (b) only)
FEED_MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Phi-4-mini",
    "Mamba-130m", "Pythia-410m", "randQwen", "Qwen3.5-9B",
]


def _get_soft(n, T=1.0, mode="loop"):
    for TT, z, _m in soft_runs(n, mode):
        if abs(TT - T) < 1e-9:
            return z
    return None


fig, ax = plt.subplots(figsize=(7.6, 4.9))
for n in FEED_MODELS:
    zc = _get_soft(n, 1.0, "loop")
    zr = _get_soft(n, 1.0, "replay")
    if zc is None or zr is None:
        continue
    ac = np.median(zc["dh"][:, -1, :].astype(float), axis=0)
    ar = np.median(zr["dh"][:, -1, :].astype(float), axis=0)
    T = min(len(ac), len(ar))
    r = ac[:T] / np.maximum(ar[:T], 1e-30)
    ax.plot(np.arange(T), r, color=COL[n], lw=1.4, label=n)
ax.axhline(1.0, color="k", ls=":", lw=0.8)
ax.set_yscale("log")
ax.set_xlim(0, 200)
ax.set_xlabel("step $t$")
ax.set_ylabel(r"$a_{\rm closed}(t)/a_{\rm replay}(t)$")
ax.set_title("The feedback ratio grows with $t$ ($T=1$)", loc="left")
ax.legend(fontsize=7.2, ncol=2)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "pack_loop_feedback.png")


# ---------------------------------------------------------------- 2 & 3. pack_loop_sampling_modes t=600 variants
SAMP_MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "Mamba-130m", "Pythia-410m", "randQwen",
]


def mode_curve(tag, mode, layer=-1):
    disk = {"loop": "loop", "crn": "crn", "replay": "replay"}[mode]
    for root in ("results/longloop_v3", "results/longloop"):
        d = os.path.join(HERE, root, tag, "T1.0", disk)
        if not os.path.isdir(d):
            d2 = os.path.join(HERE, root, tag, "T1.0")
            if mode == "loop" and os.path.exists(os.path.join(d2, "loop", "softloop.npz")):
                d = os.path.join(d2, "loop")
            else:
                continue
        p = os.path.join(d, "softloop.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        a = z["dh"][:, layer, :].astype(float)
        return a / np.maximum(a[:, [1]], 1e-30)
    return None


for logx, out_name, ttl_suffix in [
    (False, "pack_loop_sampling_modes_t600.png", "$t \\leq 600$"),
    (True, "pack_loop_sampling_modes_t600_loglog.png", "$t \\leq 600$, log--log"),
]:
    fig, axes = plt.subplots(2, 4, figsize=(16.4, 7.4))
    for ax, name in zip(axes.flat, SAMP_MODELS):
        tag = TAGS[name]
        drew = False
        for mode, c, ls, lab in [
            ("loop", "#d62728", "-", "soft (mean)"),
            ("crn", "#1f77b4", "--", "CRN (shared token)"),
            ("replay", "#2ca02c", ":", "replay (frozen orbit)"),
        ]:
            a = mode_curve(tag, mode)
            if a is None:
                continue
            Tmax = min(a.shape[1], 601)
            a = a[:, :Tmax]
            t = np.arange(Tmax)
            m = np.median(a, axis=0)
            lo, hi = np.percentile(a, [25, 75], axis=0)
            ax.fill_between(t[1:], np.maximum(lo[1:], 1e-8), hi[1:], color=c, alpha=0.10, lw=0)
            ax.plot(t[1:], m[1:], color=c, ls=ls, lw=1.3, label=f"{lab} ({a.shape[0]} dirs)")
            drew = True
        if not drew:
            ax.axis("off")
            continue
        ax.axhline(1, color="k", ls=":", lw=0.8)
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(1, 600)
        else:
            ax.set_xlim(0, 600)
        ax.set_yscale("log")
        ax.set_title(name, fontsize=8.8)
        ax.set_xlabel("step $t$", fontsize=7.2)
        ax.set_ylabel(r"$\|\delta h_t\|/\|\delta h_1\|$", fontsize=7.2)
        ax.legend(fontsize=5.8)
        ax.grid(True, which="both", alpha=0.25)
    fig.suptitle(f"Mean feedback vs sampled feedback at $T=1$ ({ttl_suffix}): only the mean destabilises",
                 fontsize=11.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_name)


# ---------------------------------------------------------------- 4-7. Ratio a_closed(t)/a_replay(t) with IQR bands and saturating fit
from scipy.optimize import curve_fit


def _sat_curve(tt, L, tau):
    return L * (1.0 - np.exp(-tt / tau))


RATIO_MODELS = list(TAGS.keys())
RATIO_DATA = {}
for name in RATIO_MODELS:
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
                _sat_curve, t[ok], lm[ok],
                p0=[max(float(lm[ok][-1]), 0.5), 50.0],
                bounds=([0.0, 0.5], [60.0, 1e5]),
                maxfev=40000,
            )
            pred = _sat_curve(t[ok], *popt)
            ss_tot = float(np.sum((lm[ok] - lm[ok].mean()) ** 2))
            r2 = float(1.0 - np.sum((lm[ok] - pred) ** 2) / ss_tot) if ss_tot > 0 else np.nan
            fit_info = dict(L=float(popt[0]), tau=float(popt[1]), r2=r2)
        except Exception:
            fit_info = None
    RATIO_DATA[name] = dict(t=t, med=med, lo=lo, hi=hi, n=ac.shape[0], fit=fit_info)

# Per-model 3x4 grids (lin-lin and lin-log)
for logy, out_name, scale_lbl in [
    (False, "pack_loop_ratio_per_model_linlin.png", "lin--lin"),
    (True, "pack_loop_ratio_per_model_linlog.png", "lin--log"),
]:
    fig, axes = plt.subplots(3, 4, figsize=(16.6, 10.6))
    for ax, name in zip(axes.flat, RATIO_MODELS):
        d = RATIO_DATA.get(name)
        if d is None:
            ax.axis("off")
            continue
        t, med, lo, hi = d["t"][1:], d["med"][1:], d["lo"][1:], d["hi"][1:]
        if logy:
            lo_p = np.maximum(lo, 1e-8)
            med_p = np.maximum(med, 1e-8)
            hi_p = np.maximum(hi, 1e-8)
        else:
            lo_p, med_p, hi_p = lo, med, hi
        c = COL.get(name, "#2ca02c")
        ax.fill_between(t, lo_p, hi_p, color=c, alpha=0.18, lw=0)
        ax.plot(t, med_p, color=c, lw=1.4, label=f"median, IQR ({d['n']} dirs)")
        if d["fit"] is not None:
            f = d["fit"]
            tt = np.linspace(1, len(d["t"]) - 1, 300)
            yy = np.exp(_sat_curve(tt, f["L"], f["tau"]))
            ax.plot(tt, yy, "k--", lw=1.1,
                    label=rf"fit $L_\infty$={f['L']:.2f}, $\tau$={f['tau']:.0f} ($R^2_{{\log}}$={f['r2']:.2f})")
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        if logy:
            ax.set_yscale("log")
        ax.set_title(f"{name} ({len(d['t'])} steps)", fontsize=8.8)
        ax.set_xlabel("step $t$", fontsize=7.4)
        ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$", fontsize=7.4)
        ax.legend(fontsize=5.8, loc="best")
        ax.grid(True, which="both", alpha=0.25)
    for j in range(len(RATIO_MODELS), 12):
        axes.flat[j].axis("off")
    fig.suptitle(rf"Feedback ratio $a_{{\mathrm{{closed}}}}(t)/a_{{\mathrm{{replay}}}}(t)$ per model ($T=1$, {scale_lbl}, band = IQR)",
                 fontsize=11.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_name)

# Single-plot all models (lin-lin and lin-log)
for logy, out_name, scale_lbl in [
    (False, "pack_loop_ratio_all_linlin.png", "lin--lin"),
    (True, "pack_loop_ratio_all_linlog.png", "lin--log"),
]:
    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    for name, d in RATIO_DATA.items():
        t, med, lo, hi = d["t"][1:], d["med"][1:], d["lo"][1:], d["hi"][1:]
        if logy:
            lo_p = np.maximum(lo, 1e-8)
            med_p = np.maximum(med, 1e-8)
            hi_p = np.maximum(hi, 1e-8)
        else:
            lo_p, med_p, hi_p = lo, med, hi
        c = COL.get(name, "gray")
        ls = "--" if name in ("Mamba-130m", "Pythia-410m", "randQwen") else "-"
        ax.fill_between(t, lo_p, hi_p, color=c, alpha=0.10, lw=0)
        ax.plot(t, med_p, color=c, ls=ls, lw=1.3, label=f"{name} ({d['n']} dirs)")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("step $t$")
    ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$")
    ax.set_title(rf"Feedback ratio $a_{{\mathrm{{closed}}}}(t)/a_{{\mathrm{{replay}}}}(t)$, all models ($T=1$, {scale_lbl}, band = IQR)",
                 loc="left")
    ax.legend(fontsize=7.0, ncol=3, loc="upper left")
    ax.grid(True, which="both", alpha=0.28)
    fig.tight_layout()
    save(fig, out_name)


# ---------------------------------------------------------------- 8. pack_loop_selfreg.png with log x-axis
SELFREG_TAGS = {
    "DeepSeek-1.5B": "ds15", "Qwen2.5-3B": "qwen25_3b", "Qwen3-4B": "qwen3_4b",
    "Phi-4-mini": "phi4mini", "Mamba-130m": "mamba130", "Pythia-410m": "pythia410",
    "randQwen": "randqwen", "Qwen3.5-9B": "qwen35_9b",
}


def _best_selfreg(tag):
    for root in ("results/longloop", "results/softloop"):
        for sub in sorted(glob.glob(os.path.join(HERE, root, tag, "T1.0*")), key=len, reverse=True):
            p = os.path.join(sub, "loop", "softloop.npz") if root.endswith("longloop") else os.path.join(sub, "softloop.npz")
            if os.path.exists(p):
                return p
    return None


def _roll(x, w):
    if len(x) <= w:
        return x
    p = w // 2
    return np.convolve(np.pad(x, p, mode="edge"), np.ones(w) / w, mode="valid")


SD = {}
for n, tg in SELFREG_TAGS.items():
    p = _best_selfreg(tg)
    if p:
        SD[n] = dict(np.load(p, allow_pickle=True))

fig, axes = plt.subplots(len(SD), 1, figsize=(13.4, 2.25 * len(SD)), sharex=False)
for ax, (n, z) in zip(np.atleast_1d(axes), SD.items()):
    a = np.median(z["dh"][:, -1, :].astype(float), axis=0)
    a = a / max(a[1], 1e-30)
    m = z["m_ref"].astype(float)
    t = np.arange(len(a))
    ax.plot(t[1:], np.maximum(a[1:], 1e-6), color="#d62728", lw=1.2, label="response $a_t$ (closed)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"$a_t$", fontsize=7.6, color="#d62728")
    ax.tick_params(axis="y", labelsize=7, colors="#d62728")
    ax.grid(True, which="both", alpha=0.2)
    ax2 = ax.twinx()
    mm = _roll(m, 21)
    ax2.plot(t[1:], mm[1:], color="#1f77b4", lw=1.0, label="margin $m_t$ (ref)")
    ax2.axhline(1.0, color="k", ls=":", lw=0.7)
    ax2.set_yscale("log")
    ax2.set_ylabel(r"$m_t$", fontsize=7.6, color="#1f77b4")
    ax2.tick_params(axis="y", labelsize=7, colors="#1f77b4")
    frac = float(np.mean(m < 1.0))
    ax.set_title(f"{n}   —   fraction of steps with $m_t<1$: {100*frac:.0f}%",
                 loc="left", fontsize=8.6)
    ax.set_xlim(1, len(a) - 1)
    ax.set_xlabel("step $t$ (log)", fontsize=7.4)
fig.tight_layout()
save(fig, "pack_loop_selfreg.png")


# ---------------------------------------------------------------- 9. pack_loop_loglog_ds15.png (fixed median/pairing + ratio without log)
from scipy.optimize import curve_fit
_zc = np.load(os.path.join(HERE, "results/longloop/ds15/T1.0/loop/softloop.npz"), allow_pickle=True)
_zr = np.load(os.path.join(HERE, "results/longloop/ds15/T1.0/replay/softloop.npz"), allow_pickle=True)
_ac = _zc["dh"][:, -1, :].astype(float); _ac = _ac / np.maximum(_ac[:, [1]], 1e-30)
_ar = _zr["dh"][:, -1, :].astype(float); _ar = _ar / np.maximum(_ar[:, [1]], 1e-30)
_T = min(_ac.shape[1], _ar.shape[1])
_ac, _ar = _ac[:, :_T], _ar[:, :_T]
_t = np.arange(_T)

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
ax = axes[0]
for _a, _c, _ls, _lab in [
    (_ac, "#d62728", "-", f"closed loop ({_T} steps, {_ac.shape[0]} dirs)"),
    (_ar, "#1f77b4", "--", f"replay (network only) ({_T} steps, {_ar.shape[0]} dirs)"),
]:
    _m = np.median(_a, axis=0)
    _lo, _hi = np.percentile(_a, [25, 75], axis=0)
    ax.fill_between(_t[1:], np.maximum(_lo[1:], 1e-8), _hi[1:], color=_c, alpha=0.12, lw=0)
    ax.plot(_t[1:], _m[1:], color=_c, ls=_ls, lw=1.3, label=_lab)
ax.axhline(1.0, color="k", ls=":", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("step $t$")
ax.set_ylabel(r"$\|\delta h_t\|/\|\delta h_1\|$")
ax.set_title("DeepSeek-1.5B: closed loop vs replay, $T=1$", loc="left", fontsize=9.4)
ax.legend(fontsize=7.2, loc="upper left"); ax.grid(True, which="both", alpha=0.28)

ax = axes[1]
_rat = _ac / np.maximum(_ar, 1e-30)
_rm = np.median(_rat, axis=0)
_rlo, _rhi = np.percentile(_rat, [25, 75], axis=0)
ax.fill_between(_t[1:], np.maximum(_rlo[1:], 1e-8), _rhi[1:], color="#2ca02c", alpha=0.14, lw=0)
ax.plot(_t[1:], _rm[1:], color="#2ca02c", lw=1.3,
        label=rf"$a_{{\mathrm{{closed}}}}(t)/a_{{\mathrm{{replay}}}}(t)$ ({_T} steps)")
_lm = np.median(np.log(np.maximum(_rat, 1e-30)), axis=0)
def _sat(tt, L, tau):
    return L * (1.0 - np.exp(-tt / tau))
_popt, _ = curve_fit(_sat, _t[1:], _lm[1:], p0=[max(_lm[-1], 1.0), 50.0],
                     bounds=([0.0, 0.5], [60.0, 5e4]), maxfev=40000)
_tt = np.linspace(1, _T - 1, 400)
_r2 = 1.0 - np.sum((_lm[1:] - _sat(_t[1:], *_popt)) ** 2) / np.sum((_lm[1:] - _lm[1:].mean()) ** 2)
ax.plot(_tt, np.exp(_sat(_tt, *_popt)), "k--", lw=1.1,
        label=rf"fit $\exp[L_\infty(1-e^{{-t/\tau}})]$: $L_\infty$={_popt[0]:.1f}, $\tau$={_popt[1]:.0f} ($R^2$={_r2:.2f})")
ax.axhline(1.0, color="k", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("step $t$")
ax.set_ylabel(r"$a_{\mathrm{closed}}(t) / a_{\mathrm{replay}}(t)$")
ax.set_title("feedback gain: saturating, not exponential", loc="left", fontsize=9.4)
ax.legend(fontsize=6.8, loc="lower right"); ax.grid(True, which="both", alpha=0.28)
fig.tight_layout()
save(fig, "pack_loop_loglog_ds15.png")
print("all requested figures generated")
