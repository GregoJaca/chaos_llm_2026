"""Fast, publication-clean single-PNG Correlation Dimension plotter."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter


def _flag_color(flag: str) -> str:
    return {
        "valid_plateau": "#059669",
        "two_regime": "#d97706",
        "loop_collapsed": "#dc2626",
        "short_band_chord": "#2563eb",
        "exceeds_ER_bound": "#7c3aed",
        "curved_no_plateau": "#6b7280",
    }.get(flag, "#111827")


def save_d2_single_png(
    res: Dict[str, Any],
    out_path: str,
    title: str,
    subtitle_extra: str = "",
    dpi: int = 108,
    figsize: Tuple[float, float] = (8.0, 3.4),
) -> None:
    """Render a compact, crisp 2-panel Correlation Dimension PNG.

    Panel A: log-log C(eps) vs eps / d_typ, showing Theiler W=50 (solid) & W=0 (dashed),
             depletion floor C=10/N, saturation C=0.10, and the fitted power law(s).
    Panel B: local slope d log C / d log eps vs eps / d_typ, with fitted D2 horizontal guide
             and the Eckmann-Ruelle finite-N ceiling 2*log10(N).
    """
    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.16, wspace=0.26)
    axs = fig.subplots(1, 2)

    eps_rel = np.asarray(res["eps_rel"], dtype=np.float64)
    w_prim = int(res["primary_theiler"])
    C_prim = np.asarray(res["curves"][w_prim], dtype=np.float64)
    fit = res["fit"]
    d_typ = float(res["d_typ"])
    n = int(res["n"])

    # ---- Panel A: Correlation Integral C(eps) ----
    ax = axs[0]
    if 0 in res["curves"] and w_prim != 0:
        c0 = np.asarray(res["curves"][0], dtype=np.float64)
        ok0 = c0 > 0
        if np.any(ok0):
            ax.loglog(eps_rel[ok0], c0[ok0], "--", color="#9ca3af", lw=1.0, label="W=0 (no Theiler)")
    okp = C_prim > 0
    if np.any(okp):
        ax.loglog(eps_rel[okp], C_prim[okp], "-", color="#1d4ed8", lw=1.7, label=f"W={w_prim}")

    ax.axhline(fit["c_dep"], color="#6b7280", ls=":", lw=0.9)
    ax.axhline(fit["c_sat"], color="#6b7280", ls=":", lw=0.9)
    if np.any(okp):
        ax.text(eps_rel[okp][0], fit["c_dep"] * 1.18, "10/N", fontsize=6.5, color="#6b7280")
        ax.text(eps_rel[okp][0], fit["c_sat"] * 1.15, "0.10", fontsize=6.5, color="#6b7280")

    # Shade & plot primary power-law fit
    if np.isfinite(fit["d2"]) and np.isfinite(fit["eps_lo"]) and fit["eps_hi"] > fit["eps_lo"]:
        xlo_r = fit["eps_lo"] / d_typ
        xhi_r = fit["eps_hi"] / d_typ
        ax.axvspan(xlo_r, xhi_r, color="#dbeafe", alpha=0.55)
        e_seg = np.geomspace(fit["eps_lo"], fit["eps_hi"], 20)
        y_seg = 10.0 ** (fit["d2"] * np.log10(e_seg) + fit["intercept"])
        ax.loglog(e_seg / d_typ, y_seg, "-", color="#dc2626", lw=2.0,
                  label=f"Fit D2={fit['d2']:.2f} (R2={fit['r2']:.3f}, {fit['fit_decades']:.2f} dec)")

    # Overlay two-regime broken power law if detected
    if fit.get("has_two_regimes") and np.isfinite(fit["eps_break"]):
        eb = fit["eps_break"]
        e1 = np.geomspace(max(eps_rel[okp][0] * d_typ * 1.1, eb * 0.25), eb, 15)
        e2 = np.geomspace(eb, min(fit["eps_hi"] * 1.1, eps_rel[okp][-1] * d_typ), 15)
        y1 = 10.0 ** (fit["d2_low"] * np.log10(e1) + fit["ic_low"])
        y2 = 10.0 ** (fit["d2_bulk"] * np.log10(e2) + fit["ic_bulk"])
        ax.loglog(e1 / d_typ, y1, "--", color="#059669", lw=1.6, label=f"Regime1 D2={fit['d2_low']:.2f}")
        ax.loglog(e2 / d_typ, y2, "--", color="#d97706", lw=1.6, label=f"Regime2 D2={fit['d2_bulk']:.2f}")

    ax.set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$", fontsize=8.5)
    ax.set_ylabel(r"$C(\varepsilon)$", fontsize=8.5)
    ax.set_title(r"(a) Correlation Integral $C(\varepsilon)$", fontsize=9.0, pad=4)
    ax.grid(True, which="both", alpha=0.22)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.4, loc="lower right", framealpha=0.88)

    # ---- Panel B: Local Slope d log C / d log eps ----
    ax = axs[1]
    if 0 in res["curves"] and w_prim != 0 and np.any(res["curves"][0] > 0):
        ok0 = res["curves"][0] > 0
        s0 = np.asarray(res["slope_w0"], dtype=np.float64)
        fin0 = np.isfinite(s0)
        if np.any(fin0):
            ax.semilogx(eps_rel[ok0][fin0], s0[fin0], "--", color="#9ca3af", lw=0.9, label="W=0 slope")

    sp = np.asarray(res["slope_prim"], dtype=np.float64)
    finp = np.isfinite(sp)
    if np.any(okp) and np.any(finp):
        ax.semilogx(eps_rel[okp][finp], sp[finp], "-", color="#1d4ed8", lw=1.5, label=f"W={w_prim} slope")

    if np.isfinite(fit["eps_lo"]) and fit["eps_hi"] > fit["eps_lo"]:
        ax.axvspan(fit["eps_lo"] / d_typ, fit["eps_hi"] / d_typ, color="#dbeafe", alpha=0.55)
    if np.isfinite(fit["d2"]):
        ax.axhline(fit["d2"], color="#dc2626", ls="--", lw=1.4, label=f"Fit D2={fit['d2']:.2f}")
    if fit.get("has_two_regimes"):
        ax.axhline(fit["d2_low"], color="#059669", ls=":", lw=1.2)
        ax.axhline(fit["d2_bulk"], color="#d97706", ls=":", lw=1.2)
    ax.axhline(fit["er_bound"], color="#7c3aed", ls=":", lw=1.1, label=f"ER bound 2log10N={fit['er_bound']:.1f}")

    # Sensible y-limits so occasional 2-pair boundary spikes don't crush the curve
    if np.any(finp):
        y_hi = max(8.0, min(35.0, float(np.nanpercentile(sp[finp], 95)) * 1.25), fit["er_bound"] * 1.15)
        if np.isfinite(fit["d2"]):
            y_hi = max(y_hi, min(35.0, fit["d2"] * 1.25))
    else:
        y_hi = 12.0
    ax.set_ylim(0.0, y_hi)
    ax.set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$", fontsize=8.5)
    ax.set_ylabel(r"Local Slope $\nu(\varepsilon) = d\log C / d\log\varepsilon$", fontsize=8.0)
    ax.set_title("(b) Local Scaling Slope", fontsize=9.0, pad=4)
    ax.grid(True, which="both", alpha=0.22)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.4, loc="upper left", framealpha=0.88)

    tw_mle = res["twonn"].get("mle", float("nan"))
    lb10 = res["mle"].get("10", float("nan"))
    lp = res["loop"]
    ltxt = f"loop(p={lp['period']}, cov={100*lp['coverage']:.0f}%)" if lp["is_loop"] else f"no-loop(prom={lp['prominence']:.2f})"
    sub = (
        f"N={n} | D2={fit['d2']:.2f} [{fit['quality_flag']}] | TwoNN={tw_mle:.2f} | "
        f"MLE10={lb10:.2f} | {ltxt}"
    )
    if subtitle_extra:
        sub = f"{sub} | {subtitle_extra}"
    fig.suptitle(f"{title}\n{sub}", fontsize=8.4, fontweight="bold", color="#111827")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", pil_kwargs={"compress_level": 6})


def save_comparison_overlay_png(
    entries: Sequence[Tuple[str, Dict[str, Any], str, str]],
    out_path: str,
    title: str,
    subtitle: str = "",
    dpi: int = 112,
    figsize: Tuple[float, float] = (8.6, 3.7),
) -> None:
    """Overlay multiple D2 curves (e.g. Closed-Loop vs Replay, Layer 1 vs Last, Mode comparisons).

    `entries`: list of (label, res_dict, color, linestyle).
    """
    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.81, bottom=0.15, wspace=0.25)
    axs = fig.subplots(1, 2)

    y_hi = 10.0
    for lbl, res, col, ls in entries:
        eps_rel = np.asarray(res["eps_rel"], dtype=np.float64)
        w = int(res["primary_theiler"])
        C = np.asarray(res["curves"][w], dtype=np.float64)
        ok = C > 0
        fit = res["fit"]
        if np.any(ok):
            axs[0].loglog(eps_rel[ok], C[ok], linestyle=ls, color=col, lw=1.6,
                          label=f"{lbl} (D2={fit['d2']:.2f}, 2NN={res['twonn'].get('mle', np.nan):.1f})")
        sp = np.asarray(res["slope_prim"], dtype=np.float64)
        fin = np.isfinite(sp)
        if np.any(ok) and np.any(fin):
            axs[1].semilogx(eps_rel[ok][fin], sp[fin], linestyle=ls, color=col, lw=1.5, label=lbl)
            y_hi = max(y_hi, min(32.0, float(np.nanpercentile(sp[fin], 93)) * 1.2))

    # Draw ER bound from first entry
    if entries:
        er = entries[0][1]["fit"]["er_bound"]
        axs[1].axhline(er, color="#7c3aed", ls=":", lw=1.1, label=f"ER bound ({er:.1f})")
        axs[0].axhline(entries[0][1]["fit"]["c_dep"], color="#6b7280", ls=":", lw=0.9)
        axs[0].axhline(0.10, color="#6b7280", ls=":", lw=0.9)

    axs[0].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$", fontsize=8.5)
    axs[0].set_ylabel(r"$C(\varepsilon)$", fontsize=8.5)
    axs[0].set_title(r"(a) Correlation Integral $C(\varepsilon)$", fontsize=9.0)
    axs[0].grid(True, which="both", alpha=0.22)
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].legend(fontsize=6.7, loc="lower right", framealpha=0.88)

    axs[1].set_ylim(0.0, y_hi)
    axs[1].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$", fontsize=8.5)
    axs[1].set_ylabel(r"Local Slope $d\log C / d\log\varepsilon$", fontsize=8.5)
    axs[1].set_title("(b) Local Scaling Slope", fontsize=9.0)
    axs[1].grid(True, which="both", alpha=0.22)
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    axs[1].legend(fontsize=6.7, loc="upper left", framealpha=0.88)

    full = title if not subtitle else f"{title}\n{subtitle}"
    fig.suptitle(full, fontsize=8.6, fontweight="bold", color="#111827")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", pil_kwargs={"compress_level": 6})
