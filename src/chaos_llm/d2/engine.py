"""Fast vectorized Correlation Dimension (D2) estimators, loop screens, and synthetic controls.

Optimizations over earlier scripts:
1. O(M) log-bin histogramming (`np.bincount`) replaces O(M log M) full upper-triangle sorting.
2. Exact Theiler-window diagonal subtraction from the band 1 <= |i-j| <= W in O(N*W).
3. Chunked streaming correlation integral (`chunked_pooled_correlation_curve`) computes exact
   pooled/cross-trajectory C(eps) for N up to 30,000+ without storing an N x N matrix in RAM.
4. Always returns a concrete, visually sensible power-law fit plus automatic two-regime
   (broken power-law) detection and honest methodological quality flags.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def pairwise_distance(
    X: np.ndarray,
    Y: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    compute_dtype: Any = np.float64,
    out_dtype: Any = np.float32,
    chunk: int = 2048,
) -> np.ndarray:
    """Compute pairwise distance matrix via chunked BLAS matrix multiplication.

    Uses mean-centered float64 Gram expansion for Euclidean distances so small
    distances (e.g. near-repeats at 1e-3 * d_typ) do not suffer catastrophic cancellation.
    """
    Xw = np.asarray(X, dtype=compute_dtype)
    is_self = Y is None
    Yw = Xw if is_self else np.asarray(Y, dtype=compute_dtype)
    n, d = Xw.shape
    m = Yw.shape[0]
    if Yw.shape[1] != d:
        raise ValueError(f"Dimension mismatch: {Xw.shape} vs {Yw.shape}")

    out = np.empty((n, m), dtype=out_dtype)
    if metric == "cosine":
        nx = np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-12)
        Xn = Xw / nx
        Yn = Xn if is_self else (Yw / np.maximum(np.linalg.norm(Yw, axis=1, keepdims=True), 1e-12))
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            sim = Xn[i0:i1] @ Yn.T
            np.clip(sim, -1.0, 1.0, out=sim)
            out[i0:i1] = (1.0 - sim).astype(out_dtype, copy=False)
    elif metric == "euclidean":
        mu = Xw.mean(axis=0, keepdims=True)
        Xc = Xw - mu
        Yc = Xc if is_self else (Yw - mu)
        sq_x = np.einsum("ij,ij->i", Xc, Xc)
        sq_y = sq_x if is_self else np.einsum("ij,ij->i", Yc, Yc)
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            g = Xc[i0:i1] @ Yc.T
            d2 = sq_x[i0:i1, None] + sq_y[None, :] - 2.0 * g
            np.maximum(d2, 0.0, out=d2)
            out[i0:i1] = np.sqrt(d2, out=d2).astype(out_dtype, copy=False)
    else:
        raise ValueError(f"Unsupported metric: {metric!r}")

    if is_self:
        np.fill_diagonal(out, 0.0)
    return out


def typical_scale(D: np.ndarray, n_sample: int = 512, seed: int = 0) -> float:
    """Robust typical separation d_typ: median over points of RMS distance to the cloud."""
    n = D.shape[0]
    if n < 2:
        return 1.0
    if n > n_sample:
        idx = np.random.default_rng(seed).choice(n, size=n_sample, replace=False)
        sub = D[np.ix_(idx, idx)].astype(np.float64)
    else:
        sub = D.astype(np.float64)
    rms = np.sqrt(np.mean(sub * sub, axis=1))
    val = float(np.median(rms))
    return val if (np.isfinite(val) and val > 1e-12) else 1.0


def _histogram_log_grid(vals: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Count values <= eps[k] in O(M) using direct log-bin indexing (no sorting)."""
    n_eps = len(eps)
    log_e0 = float(np.log(eps[0]))
    log_e1 = float(np.log(eps[-1]))
    inv_step = (n_eps - 1) / max(log_e1 - log_e0, 1e-30)

    v = np.asarray(vals, dtype=np.float64)
    counts = np.zeros(n_eps, dtype=np.int64)
    pos = v > 0.0
    if not np.all(pos):
        # Zero-distance pairs count into bin 0 (below eps[0])
        n_zero = int(v.size - np.count_nonzero(pos))
        counts[0] += n_zero
        vp = v[pos]
    else:
        vp = v

    if vp.size > 0:
        # bin k means eps[k-1] < d <= eps[k]; floor gives exact bin after edge check
        lf = (np.log(vp) - log_e0) * inv_step
        idx = np.ceil(lf).astype(np.int64)
        idx[idx < 0] = 0
        # Values strictly above eps[-1] are ignored
        keep = idx < n_eps
        if np.any(keep):
            bc = np.bincount(idx[keep], minlength=n_eps)
            counts += bc[:n_eps]
    return np.cumsum(counts)


def correlation_curves_from_distance(
    D: np.ndarray,
    eps: np.ndarray,
    theilers: Sequence[int] = (0, 50),
) -> Dict[int, Tuple[np.ndarray, int]]:
    """Compute C(eps) for multiple Theiler windows in O(N^2) using log-bin bincount."""
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    upper = D[iu]
    n_pairs_w0 = int(upper.size)
    c_w0 = _histogram_log_grid(upper, eps)

    out: Dict[int, Tuple[np.ndarray, int]] = {}
    max_w = max([int(w) for w in theilers] + [0])
    # Precompute cumulative counts for diagonals k = 1..min(max_w, n-1)
    sorted_ws = sorted(set(int(w) for w in theilers))
    if 0 in sorted_ws:
        out[0] = (c_w0.astype(np.float64) / max(n_pairs_w0, 1), n_pairs_w0)

    positive_ws = [w for w in sorted_ws if w > 0]
    if positive_ws:
        band_counts = np.zeros(len(eps), dtype=np.int64)
        band_n = 0
        w_cur = 0
        for w in positive_ws:
            w_eff = min(w, n - 1)
            if w_eff > w_cur:
                diags = np.concatenate([np.diagonal(D, offset=k) for k in range(w_cur + 1, w_eff + 1)])
                band_counts += _histogram_log_grid(diags, eps)
                band_n += int(diags.size)
                w_cur = w_eff
            rem_counts = np.maximum(c_w0 - band_counts, 0)
            rem_n = max(n_pairs_w0 - band_n, 1)
            out[w] = (rem_counts.astype(np.float64) / rem_n, int(n_pairs_w0 - band_n))
    return out


def chunked_pooled_correlation_curve(
    X: np.ndarray,
    eps: np.ndarray,
    traj_ids: Optional[np.ndarray] = None,
    theiler: int = 50,
    metric: str = "euclidean",
    chunk: int = 1024,
    mode: str = "all",
) -> Tuple[np.ndarray, int]:
    """Streaming O(N^2) C(eps) without allocating an N x N matrix.

    Supports pooling K trajectories via `traj_ids` (shape [N]):
      - `mode='all'`: exclude |i-j| <= theiler ONLY when traj_ids[i] == traj_ids[j].
      - `mode='cross_only'`: count ONLY pairs with traj_ids[i] != traj_ids[j].
      - `mode='intra_only'`: count ONLY pairs with traj_ids[i] == traj_ids[j] and |i-j| > theiler.
    """
    Xw = np.asarray(X, dtype=np.float64)
    n = Xw.shape[0]
    if traj_ids is None:
        tids = np.zeros(n, dtype=np.int32)
    else:
        tids = np.asarray(traj_ids, dtype=np.int32)

    if metric == "cosine":
        Xw = Xw / np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-12)
    else:
        Xw = Xw - Xw.mean(axis=0, keepdims=True)
    Xw32 = Xw.astype(np.float32, copy=False)
    sq = np.einsum("ij,ij->i", Xw, Xw)

    n_eps = len(eps)
    log_e0 = float(np.log(eps[0]))
    log_e1 = float(np.log(eps[-1]))
    inv_step = (n_eps - 1) / max(log_e1 - log_e0, 1e-30)

    total_counts = np.zeros(n_eps, dtype=np.int64)
    total_valid = 0
    idx_all = np.arange(n, dtype=np.int32)

    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        if metric == "cosine":
            sim = (Xw32[i0:i1] @ Xw32.T).astype(np.float64, copy=False)
            np.clip(sim, -1.0, 1.0, out=sim)
            Dblk = 1.0 - sim
        else:
            g = (Xw32[i0:i1] @ Xw32.T).astype(np.float64, copy=False)
            d2 = sq[i0:i1, None] + sq[None, :] - 2.0 * g
            np.maximum(d2, 0.0, out=d2)
            Dblk = np.sqrt(d2, out=d2)

        ii = np.arange(i0, i1, dtype=np.int32)[:, None]
        jj = idx_all[None, :]
        upper_mask = jj > ii  # count each unordered pair once

        same_traj = tids[i0:i1, None] == tids[None, :]
        if mode == "all":
            if theiler > 0:
                valid = upper_mask & ((~same_traj) | ((jj - ii) > theiler))
            else:
                valid = upper_mask
        elif mode == "cross_only":
            valid = upper_mask & (~same_traj)
        elif mode == "intra_only":
            valid = upper_mask & same_traj & ((jj - ii) > theiler if theiler > 0 else True)
        else:
            raise ValueError(f"Unknown pooling mode: {mode!r}")

        vals = Dblk[valid]
        total_valid += int(vals.size)
        if vals.size == 0:
            continue

        pos = vals > 0.0
        n_zero = int(vals.size - np.count_nonzero(pos))
        if n_zero:
            total_counts[0] += n_zero
        vp = vals[pos]
        if vp.size:
            b = np.ceil((np.log(vp) - log_e0) * inv_step).astype(np.int64)
            b[b < 0] = 0
            keep = b < n_eps
            if np.any(keep):
                total_counts += np.bincount(b[keep], minlength=n_eps)[:n_eps]

    cum = np.cumsum(total_counts)
    return cum.astype(np.float64) / max(total_valid, 1), total_valid


def local_slope(eps: np.ndarray, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute d log C / d log eps on the positive-C subset."""
    ok = C > 0.0
    e = np.asarray(eps, dtype=np.float64)[ok]
    c = np.asarray(C, dtype=np.float64)[ok]
    if len(e) < 3:
        return e, np.full(len(e), np.nan)
    return e, np.gradient(np.log(c), np.log(e), edge_order=2)


def _medfilt3(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    if len(s) < 3:
        return s.copy()
    out = s.copy()
    out[1:-1] = np.median(np.lib.stride_tricks.sliding_window_view(s, 3), axis=1)
    return out


def _ols_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (slope, intercept, r2, rmse)."""
    xm = float(x.mean())
    ym = float(y.mean())
    dx = x - xm
    dy = y - ym
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-30:
        return float("nan"), ym, 0.0, float("inf")
    slope = float(np.dot(dx, dy) / sxx)
    intercept = ym - slope * xm
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 0.0
    rmse = float(np.sqrt(ss_res / max(len(x), 1)))
    return slope, intercept, r2, rmse


def fit_correlation_dimension(
    n: int,
    n_valid_pairs: int,
    eps: np.ndarray,
    C: np.ndarray,
    is_loop: bool = False,
) -> Dict[str, Any]:
    """Always return a visually sensible power-law fit + two-regime detection + honest flags.

    Strategy:
    1. Define the physically meaningful fitting band [C_min, C_max] where:
         C_min = max(5 / N, 25 / n_valid_pairs)  (above finite-sample shot noise)
         C_max = 0.22                            (below global saturation)
       Also track the stricter standard band [10 / N, 0.10] for reporting span & ER check.
    2. Search over all contiguous windows in [C_min, C_max] with span >= min(0.20, 0.65 * band_dec)
       and >= 6 points, maximizing `width_dec - 12 * rmse_log10C - 0.12 * slope_drift`
       so we pick the longest genuinely linear segment (what a human eye fits), NOT a 2-step max-R2 trick.
    3. Test a continuous broken power-law (2-regime fit) across the full band [C_min, C_max].
       If BIC improves by > 12 and the two slopes differ by >= 35%, record `two_regime`!
    """
    N = int(n)
    ok = (C > 0.0) & np.isfinite(C) & np.isfinite(eps) & (eps > 0.0)
    e = np.asarray(eps, dtype=np.float64)[ok]
    c = np.asarray(C, dtype=np.float64)[ok]
    if len(e) < 4:
        return dict(
            d2=float("nan"), intercept=float("nan"), r2=float("nan"), rmse=float("nan"),
            eps_lo=float("nan"), eps_hi=float("nan"), fit_decades=0.0,
            band_decades=0.0, strict_decades=0.0, slope_drift=float("nan"),
            has_two_regimes=False, d2_low=float("nan"), d2_bulk=float("nan"),
            eps_break=float("nan"), two_regime_bic_gain=0.0,
            er_bound=float(2.0 * np.log10(max(N, 10))),
            quality_flag="insufficient_points",
            c_dep=float(10.0 / max(N, 1)), c_sat=0.10,
        )

    _, s_raw = local_slope(e, c)
    s_med = _medfilt3(s_raw)
    lx = np.log10(e)
    ly = np.log10(c)

    c_dep_strict = 10.0 / max(N, 1)
    c_sat_strict = 0.10
    if np.any(c >= c_dep_strict) and np.any(c <= c_sat_strict):
        e_dep_s = float(10.0 ** np.interp(np.log10(c_dep_strict), ly, lx))
        e_sat_s = float(10.0 ** np.interp(np.log10(c_sat_strict), ly, lx))
        strict_dec = float(max(0.0, np.log10(max(e_sat_s, 1e-30) / max(e_dep_s, 1e-30))))
    else:
        strict_dec = 0.0

    c_min = max(5.0 / max(N, 1), 25.0 / max(n_valid_pairs, 1))
    c_max = 0.22
    band_idx = np.flatnonzero((c >= c_min) & (c <= c_max))
    # Ensure at least 6 points if possible by expanding slightly around C ~ 0.03
    if len(band_idx) < 6:
        mid_k = int(np.argmin(np.abs(c - min(0.05, max(c_min * 2.0, 0.01)))))
        lo_k = max(0, mid_k - 3)
        hi_k = min(len(e), lo_k + 6)
        lo_k = max(0, hi_k - 6)
        band_idx = np.arange(lo_k, hi_k)

    b0, b1 = int(band_idx[0]), int(band_idx[-1])
    band_dec = float(max(0.0, lx[b1] - lx[b0]))

    min_pts = min(6, len(band_idx))
    min_dec = min(0.20, 0.60 * band_dec)

    best_score = -1e18
    best = None
    for i in range(b0, b1 - min_pts + 2):
        for j in range(i + min_pts - 1, b1 + 1):
            w_dec = float(lx[j] - lx[i])
            if w_dec < min_dec and j - i + 1 < len(band_idx):
                continue
            sl, ic, r2, rmse = _ols_fit(lx[i : j + 1], ly[i : j + 1])
            if not np.isfinite(sl) or sl <= 0.0:
                continue
            seg_s = s_med[i : j + 1]
            fin = seg_s[np.isfinite(seg_s)]
            drift = float(np.percentile(fin, 90) - np.percentile(fin, 10)) if fin.size >= 3 else 0.0
            # Prefer wide, linear, flat-slope fits
            score = w_dec - 14.0 * rmse - 0.08 * drift + 0.5 * r2
            if score > best_score:
                best_score = score
                best = (sl, ic, r2, rmse, float(e[i]), float(e[j]), w_dec, drift)

    if best is None:
        sl, ic, r2, rmse = _ols_fit(lx[b0 : b1 + 1], ly[b0 : b1 + 1])
        best = (sl, ic, r2, rmse, float(e[b0]), float(e[b1]), band_dec, float("nan"))

    d2, ic, r2, rmse, eps_lo, eps_hi, fit_dec, drift = best

    # Also compute full-band single-line OLS & test 2-regime broken power-law over [b0..b1]
    has_two = False
    d2_low = float("nan")
    d2_bulk = float("nan")
    ic_low = float("nan")
    ic_bulk = float("nan")
    eps_break = float("nan")
    bic_gain = 0.0

    xb_idx = np.flatnonzero((c >= max(80.0 / max(n_valid_pairs, 1), 3e-4)) & (c <= 0.22))
    if len(xb_idx) >= 12:
        xb = lx[xb_idx]
        yb = ly[xb_idx]
        nb = len(xb)
        band_dec_2r = float(xb[-1] - xb[0])
    else:
        xb = lx[b0 : b1 + 1]
        yb = ly[b0 : b1 + 1]
        nb = len(xb)
        band_dec_2r = band_dec
    if nb >= 12 and band_dec_2r >= 0.25:
        _, _, _, rmse_1 = _ols_fit(xb, yb)
        sse_1 = max((rmse_1 ** 2) * nb, 1e-12)
        bic_1 = nb * np.log(sse_1 / nb) + 2.0 * np.log(nb)

        best_sse2 = float("inf")
        best_2 = None
        for k in range(5, nb - 5):
            dec_l = xb[k] - xb[0]
            dec_r = xb[-1] - xb[k]
            if dec_l < 0.12 or dec_r < 0.12:
                continue
            # Continuous piecewise linear fit at knot xk = xb[k]:
            # y = a + s1 * min(x - xk, 0) + s2 * max(x - xk, 0)
            dx = xb - xb[k]
            A = np.column_stack([np.ones(nb), np.minimum(dx, 0.0), np.maximum(dx, 0.0)])
            coef, _, _, _ = np.linalg.lstsq(A, yb, rcond=None)
            a0, s1, s2 = float(coef[0]), float(coef[1]), float(coef[2])
            if s1 <= 0.05 or s2 <= 0.05:
                continue
            pred = A @ coef
            sse2 = float(np.sum((yb - pred) ** 2))
            if sse2 < best_sse2:
                best_sse2 = sse2
                best_2 = (k, a0, s1, s2, pred)

        if best_2 is not None:
            k, a0, s1, s2, pred = best_2
            sse_2 = max(best_sse2, 1e-12)
            bic_2 = nb * np.log(sse_2 / nb) + 4.0 * np.log(nb)
            bic_gain = float(bic_1 - bic_2)
            rel_diff = abs(s2 - s1) / max(min(abs(s1), abs(s2)), 0.3)
            # Check both halves individually look linear enough
            _, _, r2_l, _ = _ols_fit(xb[: k + 1], yb[: k + 1])
            _, _, r2_r, _ = _ols_fit(xb[k:], yb[k:])
            if bic_gain > 12.0 and rel_diff >= 0.35 and r2_l >= 0.94 and r2_r >= 0.94:
                has_two = True
                d2_low = s1
                d2_bulk = s2
                xk = float(xb[k])
                ic_low = a0 - s1 * xk
                ic_bulk = a0 - s2 * xk
                eps_break = float(10.0 ** xk)

    er_bound = float(2.0 * np.log10(max(N, 10)))
    tol_flat = max(0.25, 0.12 * abs(d2)) if np.isfinite(d2) else 0.25
    if is_loop:
        qflag = "loop_collapsed"
    elif has_two:
        qflag = "two_regime"
    elif fit_dec >= 0.35 and np.isfinite(drift) and drift <= tol_flat and r2 >= 0.99 and d2 <= er_bound:
        qflag = "valid_plateau"
    elif strict_dec < 0.25:
        qflag = "narrow_band_chord"
    elif np.isfinite(d2) and d2 > er_bound:
        qflag = "exceeds_ER_bound"
    else:
        qflag = "curved_no_plateau"

    return dict(
        d2=float(d2),
        intercept=float(ic),
        r2=float(r2),
        rmse=float(rmse),
        eps_lo=float(eps_lo),
        eps_hi=float(eps_hi),
        fit_decades=float(fit_dec),
        band_decades=float(band_dec),
        strict_decades=float(strict_dec),
        slope_drift=float(drift),
        has_two_regimes=bool(has_two),
        d2_low=float(d2_low),
        d2_bulk=float(d2_bulk),
        ic_low=float(ic_low),
        ic_bulk=float(ic_bulk),
        eps_break=float(eps_break),
        two_regime_bic_gain=float(bic_gain),
        er_bound=er_bound,
        quality_flag=qflag,
        c_dep=float(c_dep_strict),
        c_sat=float(c_sat_strict),
    )


def twonn_estimator(D: np.ndarray, max_n: int = 3000) -> Dict[str, Any]:
    """TwoNN intrinsic dimension: MLE 1/<ln mu> and Pareto CDF OLS slope."""
    n = D.shape[0]
    m = min(n, max_n)
    sub = np.array(D[:m, :m], dtype=np.float64, copy=True)
    sub.flat[:: m + 1] = np.inf
    part = np.partition(sub, 2, axis=1)[:, :2]
    part.sort(axis=1)
    r1, r2 = part[:, 0], part[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = r2 / np.maximum(r1, 1e-30)
    good = np.isfinite(mu) & (mu > 1.0) & (r1 > 1e-12)
    mu_g = np.sort(mu[good])
    if len(mu_g) < 20:
        return dict(mle=float("nan"), cdf_fit=float("nan"), n=int(len(mu_g)), n_dropped=int(m - len(mu_g)))
    F = (np.arange(len(mu_g)) + 1.0) / len(mu_g)
    okc = (1.0 - F) > 1e-9
    cdf_fit = float(np.polyfit(np.log(mu_g[okc]), -np.log(1.0 - F[okc]), 1)[0])
    mle = float(1.0 / np.mean(np.log(mu_g)))
    return dict(mle=mle, cdf_fit=cdf_fit, n=int(len(mu_g)), n_dropped=int(m - len(mu_g)))


def levina_bickel_mle(D: np.ndarray, ks: Sequence[int] = (5, 10, 20), max_n: int = 3000) -> Dict[str, float]:
    """Levina-Bickel kNN MLE intrinsic dimension."""
    n = D.shape[0]
    m = min(n, max_n)
    sub = np.array(D[:m, :m], dtype=np.float64, copy=True)
    sub.flat[:: m + 1] = np.inf
    kmax = min(max(ks), m - 1)
    if kmax < 3:
        return {}
    part = np.partition(sub, kmax, axis=1)[:, :kmax]
    part.sort(axis=1)
    out: Dict[str, float] = {}
    for k in ks:
        if k >= m:
            continue
        r0 = np.maximum(part[:, : k - 1], 1e-12)
        rk = np.maximum(part[:, k - 1 : k], 1e-12)
        mk = np.mean(np.log(rk) - np.log(r0), axis=1)
        valid = mk > 1e-12
        if np.any(valid):
            out[str(k)] = float(np.mean(1.0 / mk[valid]))
        else:
            out[str(k)] = float("nan")
    return out


def loop_screen(D: np.ndarray, d_typ: float, max_lag: int = 250) -> Dict[str, Any]:
    """Detect repeating/drifting loops via lag-distance prominence and return coverage."""
    n = D.shape[0]
    lags = np.arange(1, min(max_lag, n - 3))
    if len(lags) < 12:
        return dict(is_loop=False, period=None, prominence=float("nan"), coverage=0.0, rel_nearest=float("nan"))

    md = np.array([float(np.mean(np.diagonal(D, int(k)))) for k in lags], dtype=np.float64) / max(d_typ, 1e-30)
    prom = np.full(len(md), np.inf)
    for i in range(3, len(md) - 3):
        nb = np.concatenate([md[i - 3 : i], md[i + 1 : i + 4]])
        prom[i] = md[i] / max(float(np.median(nb)), 1e-30)

    cand = np.where(prom < 0.55)[0]
    idx = int(cand[0]) if len(cand) else int(np.argmin(prom))
    lag = int(lags[idx])
    dg = np.diagonal(D, lag) / max(d_typ, 1e-30)
    cov = float(np.mean(dg < 0.10))

    # Nearest non-adjacent twin (|i-j| >= min(50, n//5))
    w = min(50, max(5, n // 5))
    m = np.array(D, dtype=np.float32, copy=True)
    np.fill_diagonal(m, np.inf)
    for k in range(1, w + 1):
        np.fill_diagonal(m[k:], np.inf)
        np.fill_diagonal(m[:, k:], np.inf)
    rel_nn = float(np.median(m.min(axis=1)) / max(d_typ, 1e-30))

    is_loop = bool((prom[idx] < 0.60 and cov > 0.15) or (cov > 0.30))
    return dict(
        is_loop=is_loop,
        period=lag if is_loop or cov > 0.05 else None,
        best_lag=lag,
        prominence=float(prom[idx]),
        coverage=cov,
        rel_nearest=rel_nn,
    )


def _build_eps_grid(D: np.ndarray, d_typ: float, n_eps: int = 100) -> np.ndarray:
    """Build dense log-spaced epsilon grid covering both tiny repeats and bulk saturation."""
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = D[iu]
    pos = vals[vals > 1e-12]
    lo_abs = float(np.quantile(pos, 0.0005)) * 0.8 if pos.size else d_typ * 1e-3
    lo_abs = max(min(lo_abs, d_typ * 5e-3), d_typ * 1e-4)
    hi_abs = max(float(np.quantile(vals, 0.995)) * 1.05, d_typ * 1.8) if vals.size else d_typ * 2.5
    if hi_abs <= lo_abs * 1.5:
        hi_abs = lo_abs * 10.0
    return np.geomspace(lo_abs, hi_abs, n_eps)


def analyze_distance_matrix(
    D: np.ndarray,
    theilers: Sequence[int] = (0, 50),
    n_eps: int = 100,
    primary_theiler: int = 50,
    compute_nn: bool = True,
) -> Dict[str, Any]:
    """Full D2 + local slope + TwoNN + MLE + loop diagnostics from a precomputed [N, N] D."""
    n = D.shape[0]
    d_typ = typical_scale(D)
    eps = _build_eps_grid(D, d_typ, n_eps=n_eps)

    eff_theilers = tuple(sorted(set(int(min(w, max(0, n // 4))) if w > 0 else 0 for w in theilers)))
    p_theiler = min(primary_theiler, max(0, n // 4)) if primary_theiler > 0 else 0
    if p_theiler not in eff_theilers:
        eff_theilers = tuple(sorted(set(eff_theilers) | {p_theiler}))

    curves = correlation_curves_from_distance(D, eps, theilers=eff_theilers)
    lscreen = loop_screen(D, d_typ)

    # Fit on primary_theiler (fallback to W=0 if primary leaves too few pairs)
    C_prim, nv_prim = curves[p_theiler]
    if np.count_nonzero(C_prim > 0) < 6 and 0 in curves:
        C_prim, nv_prim = curves[0]
        p_theiler_used = 0
    else:
        p_theiler_used = p_theiler

    fit_prim = fit_correlation_dimension(n, nv_prim, eps, C_prim, is_loop=lscreen["is_loop"])
    fit_w0 = fit_correlation_dimension(n, curves[0][1], eps, curves[0][0], is_loop=lscreen["is_loop"]) if 0 in curves else fit_prim

    _, slope_prim = local_slope(eps, C_prim)
    _, slope_w0 = local_slope(eps, curves[0][0]) if 0 in curves else (eps, slope_prim)

    # Distance CV
    iu = np.triu_indices(n, k=1)
    vals = D[iu].astype(np.float64)
    dist_cv = float(np.std(vals) / max(np.mean(vals), 1e-30)) if vals.size else float("nan")

    tw = twonn_estimator(D) if compute_nn else {"mle": float("nan"), "cdf_fit": float("nan")}
    mle = levina_bickel_mle(D) if compute_nn else {}

    return {
        "n": int(n),
        "d_typ": float(d_typ),
        "dist_cv": dist_cv,
        "eps": eps,
        "eps_rel": eps / d_typ,
        "primary_theiler": int(p_theiler_used),
        "curves": {int(w): c for w, (c, _) in curves.items()},
        "n_valid_pairs": {int(w): nv for w, (_, nv) in curves.items()},
        "slope_prim": slope_prim,
        "slope_w0": slope_w0,
        "fit": fit_prim,
        "fit_w0": fit_w0,
        "loop": lscreen,
        "twonn": tw,
        "mle": mle,
    }


def analyze_point_cloud(
    X: np.ndarray,
    metric: str = "euclidean",
    theilers: Sequence[int] = (0, 50),
    n_eps: int = 100,
    primary_theiler: int = 50,
    compute_nn: bool = True,
) -> Dict[str, Any]:
    """Compute distance matrix and run full D2 analysis on [N, D] states."""
    D = pairwise_distance(X, metric=metric, compute_dtype=np.float64, out_dtype=np.float32)
    res = analyze_distance_matrix(
        D, theilers=theilers, n_eps=n_eps, primary_theiler=primary_theiler, compute_nn=compute_nn
    )
    res["metric"] = metric
    res["dim"] = int(X.shape[1])
    return res


def make_synthetic_attractor(kind: str, n: int = 2000, seed: int = 0) -> np.ndarray:
    """Generate clean dynamical-systems & null reference point clouds."""
    rng = np.random.default_rng(seed)
    if kind == "henon":
        x, y = 0.1, 0.1
        pts = np.empty((n, 2), dtype=np.float64)
        for i in range(-1000, n):
            x, y = 1.0 - 1.4 * x * x + 0.3 * y, x
            if i >= 0:
                pts[i] = (x, y)
        return pts
    if kind == "lorenz":
        dt = 0.02
        burn = 2000
        total = burn + n * 2
        v = np.array([1.0, 1.0, 20.0]) + 0.01 * rng.standard_normal(3)
        pts = []
        s, r, b = 10.0, 28.0, 8.0 / 3.0
        for i in range(total):
            dv = np.array([s * (v[1] - v[0]), v[0] * (r - v[2]) - v[1], v[0] * v[1] - b * v[2]])
            v2 = v + 0.5 * dt * dv
            dv2 = np.array([s * (v2[1] - v2[0]), v2[0] * (r - v2[2]) - v2[1], v2[0] * v2[1] - b * v2[2]])
            v = v + dt * dv2
            if i >= burn and (i - burn) % 2 == 0:
                pts.append(v.copy())
        return np.asarray(pts[:n], dtype=np.float64)
    if kind == "torus3":
        t = np.arange(n, dtype=np.float64)
        w1, w2, w3 = 0.21, 0.21 * np.sqrt(2), 0.21 * np.sqrt(3)
        return np.column_stack([
            np.cos(w1 * t), np.sin(w1 * t),
            np.cos(w2 * t), np.sin(w2 * t),
            np.cos(w3 * t), np.sin(w3 * t),
        ])
    if kind == "limit_cycle_drift":
        t = np.arange(n, dtype=np.float64)
        ang = 2 * np.pi * t / 40.0
        return np.column_stack([np.cos(ang), np.sin(ang), 0.0005 * t]) + 0.015 * rng.standard_normal((n, 3))
    if kind == "gaussian_10d":
        return rng.standard_normal((n, 10))
    if kind == "gaussian_50d":
        return rng.standard_normal((n, 50))
    if kind == "random_walk_50d":
        return np.cumsum(rng.standard_normal((n, 50)), axis=0)
    raise ValueError(f"Unknown synthetic kind: {kind!r}")
