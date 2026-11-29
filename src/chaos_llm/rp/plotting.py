"""Fast, high-contrast headless Recurrence Plot renderer using FigureCanvasAgg."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch


_DIFF_CMAP = ListedColormap(["#1d4ed8", "#ffffff", "#dc2626"])
_DIFF4_CMAP = ListedColormap(["#1d4ed8", "#ffffff", "#111827", "#dc2626"])


def _downsample_binary_or(R: np.ndarray, max_dim: int = 1200) -> np.ndarray:
    """Downsample oversized binary matrices with logical-OR max pooling."""
    n, m = R.shape
    if n <= max_dim and m <= max_dim:
        return R
    step_r = int(np.ceil(n / max_dim))
    step_c = int(np.ceil(m / max_dim))
    h = (n // step_r) * step_r
    w = (m // step_c) * step_c
    blk = R[:h, :w].reshape(n // step_r, step_r, m // step_c, step_c)
    return np.any(blk, axis=(1, 3))


def _downsample_signed_mode(M: np.ndarray, max_dim: int = 1200) -> np.ndarray:
    """Downsample signed ternary maps preserving non-zero signal."""
    n, m = M.shape
    if n <= max_dim and m <= max_dim:
        return M
    step_r = int(np.ceil(n / max_dim))
    step_c = int(np.ceil(m / max_dim))
    h = (n // step_r) * step_r
    w = (m // step_c) * step_c
    blk = M[:h, :w].reshape(n // step_r, step_r, m // step_c, step_c)
    pos = np.max(blk, axis=(1, 3))
    neg = np.min(blk, axis=(1, 3))
    return np.where(np.abs(pos) >= np.abs(neg), pos, neg)


def save_binary_rp(
    R: np.ndarray,
    out_path: str,
    title: str = "",
    xlabel: str = "Step j",
    ylabel: str = "Step i",
    subtitle: str = "",
    onset_idx: Optional[int] = None,
    dpi: int = 160,
    figsize: Tuple[float, float] = (5.2, 5.2),
    max_render_dim: int = 1200,
) -> None:
    """Render a crisp publication-style black-on-white Recurrence Plot PNG."""
    n, m = R.shape
    R_disp = _downsample_binary_or(np.asarray(R, dtype=bool), max_dim=max_render_dim)

    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.87, bottom=0.12)
    ax = fig.add_subplot(111)
    ax.imshow(
        R_disp.astype(np.uint8),
        cmap="binary",
        vmin=0,
        vmax=1,
        origin="lower",
        aspect="equal",
        extent=[0, m, 0, n],
        interpolation="nearest",
    )

    if onset_idx is not None and 0 < onset_idx < min(n, m):
        ax.axvline(onset_idx, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.85)
        ax.axhline(onset_idx, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.85)

    ax.set_xlabel(xlabel, fontsize=9.5, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9.5, labelpad=4)
    ax.tick_params(labelsize=8.5)
    full_title = title if not subtitle else f"{title}\n{subtitle}"
    if full_title:
        mlen = max(len(title), len(subtitle))
        fsize = 6.8 if mlen > 68 else (7.6 if mlen > 54 else 8.6)
        ax.set_title(full_title, fontsize=fsize, pad=7)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", pil_kwargs={"compress_level": 1})


def save_diff_rp(
    R_a: np.ndarray,
    R_b: np.ndarray,
    out_path: str,
    title: str = "",
    subtitle: str = "",
    label_a: str = "A only (+1)",
    label_b: str = "B only (-1)",
    xlabel: str = "Step j",
    ylabel: str = "Step i",
    show_shared_black: bool = True,
    dpi: int = 160,
    figsize: Tuple[float, float] = (5.4, 5.2),
    max_render_dim: int = 1100,
) -> None:
    """Render comparison RP distinguishing A-only, B-only, and shared recurrences."""
    Ra = np.asarray(R_a, dtype=bool)
    Rb = np.asarray(R_b, dtype=bool)
    n = min(Ra.shape[0], Rb.shape[0])
    m = min(Ra.shape[1], Rb.shape[1])
    Ra, Rb = Ra[:n, :m], Rb[:n, :m]

    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.87, bottom=0.12)
    ax = fig.add_subplot(111)

    if show_shared_black:
        if n > max_render_dim or m > max_render_dim:
            step = int(np.ceil(max(n, m) / max_render_dim))
            h, w = (n // step) * step, (m // step) * step
            ra_ds = np.any(Ra[:h, :w].reshape(n // step, step, m // step, step), axis=(1, 3))
            rb_ds = np.any(Rb[:h, :w].reshape(n // step, step, m // step, step), axis=(1, 3))
        else:
            ra_ds, rb_ds = Ra, Rb
        code = np.ones_like(ra_ds, dtype=np.int8)
        code[rb_ds & ~ra_ds] = 0
        code[ra_ds & rb_ds] = 2
        code[ra_ds & ~rb_ds] = 3
        ax.imshow(
            code,
            cmap=_DIFF4_CMAP,
            vmin=0,
            vmax=3,
            origin="lower",
            aspect="equal",
            extent=[0, m, 0, n],
            interpolation="nearest",
        )
    else:
        diff = _downsample_signed_mode(Ra.astype(np.int8) - Rb.astype(np.int8), max_dim=max_render_dim)
        ax.imshow(
            diff,
            cmap=_DIFF_CMAP,
            vmin=-1,
            vmax=1,
            origin="lower",
            aspect="equal",
            extent=[0, m, 0, n],
            interpolation="nearest",
        )

    ax.set_xlabel(xlabel, fontsize=9.5, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9.5, labelpad=4)
    ax.tick_params(labelsize=8.5)

    patches = [
        Patch(facecolor="#dc2626", label=label_a),
        Patch(facecolor="#1d4ed8", label=label_b),
    ]
    if show_shared_black:
        patches.append(Patch(facecolor="#111827", label="Shared"))
    ax.legend(handles=patches, loc="upper left", fontsize=7.5, framealpha=0.88, edgecolor="#d1d5db")

    full_title = title if not subtitle else f"{title}\n{subtitle}"
    if full_title:
        mlen = max(len(title), len(subtitle))
        fsize = 6.8 if mlen > 68 else (7.6 if mlen > 54 else 8.6)
        ax.set_title(full_title, fontsize=fsize, pad=7)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", pil_kwargs={"compress_level": 1})


def save_continuous_rp(
    M: np.ndarray,
    out_path: str,
    title: str = "",
    subtitle: str = "",
    cmap: str = "viridis_r",
    cbar_label: str = "Cosine distance",
    xlabel: str = "Step j",
    ylabel: str = "Step i",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    symmetric_zero: bool = False,
    dpi: int = 160,
    figsize: Tuple[float, float] = (6.1, 5.2),
    max_render_dim: int = 1000,
) -> None:
    """Render unthresholded distance matrix or continuous difference matrix."""
    arr = np.asarray(M, dtype=np.float32)
    n, m = arr.shape
    if n > max_render_dim or m > max_render_dim:
        step_r = int(np.ceil(n / max_render_dim))
        step_c = int(np.ceil(m / max_render_dim))
        h, w = (n // step_r) * step_r, (m // step_c) * step_c
        arr = arr[:h, :w].reshape(n // step_r, step_r, m // step_c, step_c).mean(axis=(1, 3))

    if symmetric_zero:
        lim = float(np.nanquantile(np.abs(arr), 0.99)) if vmin is None else max(abs(float(vmin)), abs(float(vmax or vmin)))
        lim = max(lim, 1e-6)
        vmin_use, vmax_use = -lim, lim
    else:
        vmin_use = float(np.nanmin(arr)) if vmin is None else float(vmin)
        vmax_use = float(np.nanquantile(arr, 0.995)) if vmax is None else float(vmax)
        if vmax_use <= vmin_use:
            vmax_use = vmin_use + 1e-6

    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.12, right=0.78, top=0.87, bottom=0.12)
    ax = fig.add_subplot(111)
    im = ax.imshow(
        arr,
        cmap=cmap,
        vmin=vmin_use,
        vmax=vmax_use,
        origin="lower",
        aspect="equal",
        extent=[0, m, 0, n],
        interpolation="nearest",
    )
    cax = fig.add_axes([0.805, 0.12, 0.028, 0.75])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(cbar_label, fontsize=8.5, labelpad=6)
    ax.set_xlabel(xlabel, fontsize=9.5, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9.5, labelpad=4)
    ax.tick_params(labelsize=8.5)
    full_title = title if not subtitle else f"{title}\n{subtitle}"
    if full_title:
        mlen = max(len(title), len(subtitle))
        fsize = 6.8 if mlen > 68 else (7.6 if mlen > 54 else 8.6)
        ax.set_title(full_title, fontsize=fsize, pad=7)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", pil_kwargs={"compress_level": 1})
