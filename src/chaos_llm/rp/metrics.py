"""Vectorized distance, thresholding, RQA, surrogate, and comparison primitives."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import as_strided


def pairwise_distance(
    X: np.ndarray,
    Y: Optional[np.ndarray] = None,
    metric: str = "cosine",
    compute_dtype: Any = np.float64,
    out_dtype: Any = np.float32,
) -> np.ndarray:
    """Compute pairwise distance matrix via vectorized BLAS matrix multiplication.

    Supports self-distance (``Y is None``) and cross-distance (``Y is not None``)
    for ``metric="cosine"`` (1 - cos similarity) or ``metric="euclidean"``.
    For Euclidean distance, vectors are mean-centered by ``X.mean(0)`` prior to
    the Gram expansion to avoid catastrophic cancellation around centroids.
    """
    Xw = np.asarray(X, dtype=compute_dtype)
    is_self = Y is None
    Yw = Xw if is_self else np.asarray(Y, dtype=compute_dtype)

    if Xw.ndim != 2 or Yw.ndim != 2 or Xw.shape[1] != Yw.shape[1]:
        raise ValueError(f"Expected compatible 2D arrays, got {Xw.shape} and {Yw.shape}")

    if metric == "cosine":
        nx = np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-12)
        Xn = Xw / nx
        if is_self:
            sim = Xn @ Xn.T
        else:
            ny = np.maximum(np.linalg.norm(Yw, axis=1, keepdims=True), 1e-12)
            sim = Xn @ (Yw / ny).T
        np.clip(sim, -1.0, 1.0, out=sim)
        D = 1.0 - sim
    elif metric == "euclidean":
        mu = Xw.mean(axis=0, keepdims=True)
        Xc = Xw - mu
        Yc = Xc if is_self else (Yw - mu)
        sq_x = np.sum(Xc * Xc, axis=1, keepdims=True)
        sq_y = sq_x.T if is_self else np.sum(Yc * Yc, axis=1, keepdims=True).T
        d2 = sq_x + sq_y - 2.0 * (Xc @ Yc.T)
        np.maximum(d2, 0.0, out=d2)
        D = np.sqrt(d2, out=d2)
    else:
        raise ValueError(f"Unsupported metric: {metric!r}")

    if is_self:
        np.fill_diagonal(D, 0.0)
    return D.astype(out_dtype, copy=False)


def _valid_mask_2d(n: int, m: int, theiler: int) -> np.ndarray:
    """Compact boolean mask where |i - j| >= theiler without 64-bit np.indices."""
    if theiler <= 0:
        return np.ones((n, m), dtype=bool)
    ii = np.arange(n, dtype=np.int32)[:, None]
    jj = np.arange(m, dtype=np.int32)[None, :]
    return np.abs(ii - jj) >= int(theiler)


def _valid_offdiag_values(
    D: np.ndarray,
    theiler: int = 1,
    symmetric: bool = True,
) -> np.ndarray:
    """Extract distances with |i - j| >= theiler into a compact 1D array."""
    n, m = D.shape
    theiler = max(0, int(theiler))
    if symmetric and n == m:
        iu = np.triu_indices(n, k=theiler)
        return D[iu]
    if theiler <= 0:
        return D.ravel()
    return D[_valid_mask_2d(n, m, theiler)]


def _fast_quantile_partition(vals: np.ndarray, q: float) -> float:
    """Compute quantile in O(M) via np.partition without sorting."""
    vals = np.asarray(vals)
    if not np.all(np.isfinite(vals)):
        vals = vals[np.isfinite(vals)]
    k_tot = vals.size
    if k_tot == 0:
        return 0.0
    q = float(np.clip(q, 0.0, 1.0))
    pos = q * (k_tot - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return float(np.partition(vals, lo)[lo])
    part = np.partition(vals, (lo, hi))
    frac = pos - lo
    return float(part[lo] * (1.0 - frac) + part[hi] * frac)


def select_threshold(
    D: np.ndarray,
    target_rr: float = 0.05,
    method: str = "quantile",
    theiler: int = 1,
    value: Optional[float] = None,
    symmetric: bool = True,
    _cached_vals: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Select recurrence threshold epsilon from distance matrix D."""
    vals = _valid_offdiag_values(D, theiler=theiler, symmetric=symmetric) if _cached_vals is None else _cached_vals
    vals_fin = vals if np.all(np.isfinite(vals)) else vals[np.isfinite(vals)]
    if vals_fin.size == 0:
        return 0.0, {"method": method, "target_rr": target_rr, "eps": 0.0, "n_valid": 0}

    med = _fast_quantile_partition(vals_fin, 0.5)
    std = float(np.std(vals_fin, dtype=np.float64))
    diam = float(np.max(vals_fin))
    dmin = float(np.min(vals_fin))
    frac_zero = float(np.mean(vals_fin <= 1e-7))

    if method == "quantile":
        eps = _fast_quantile_partition(vals_fin, target_rr)
    elif method == "fixed_eps":
        if value is None:
            raise ValueError("method='fixed_eps' requires value")
        eps = float(value)
    elif method == "rel_std":
        coeff = 0.1 if value is None else float(value)
        eps = coeff * std
    elif method == "rel_diam":
        coeff = 0.1 if value is None else float(value)
        eps = coeff * diam
    elif method == "rel_median":
        coeff = 0.5 if value is None else float(value)
        eps = coeff * med
    else:
        raise ValueError(f"Unsupported threshold method: {method!r}")

    info = {
        "method": method,
        "target_rr": float(target_rr) if method == "quantile" else np.nan,
        "eps": float(eps),
        "d_min": dmin,
        "d_median": med,
        "d_mean": float(np.mean(vals_fin, dtype=np.float64)),
        "d_std": std,
        "d_max": diam,
        "frac_near_zero": frac_zero,
        "n_valid": int(vals_fin.size),
    }
    return float(eps), info


def threshold_matrix(
    D: np.ndarray,
    target_rr: float = 0.05,
    method: str = "quantile",
    theiler: int = 1,
    value: Optional[float] = None,
    symmetric: bool = True,
    keep_loi: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Threshold distance matrix D into a boolean Recurrence Plot R."""
    n, m = D.shape
    theiler = max(0, int(theiler))

    if method == "fan":
        valid_mask = _valid_mask_2d(n, m, theiler)
        D_work = np.where(valid_mask & np.isfinite(D), D, np.inf)
        R = np.zeros((n, m), dtype=bool)
        n_valid_row = valid_mask.sum(axis=1)
        ks = np.maximum(1, np.rint(target_rr * n_valid_row).astype(np.int64))
        ks = np.minimum(ks, np.maximum(1, n_valid_row))
        kmax = min(int(ks.max()) if ks.size else 1, m)
        idx = np.argpartition(D_work, kth=max(0, kmax - 1), axis=1)[:, :kmax]
        row_arange = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], idx.shape)
        col_rank = np.arange(kmax, dtype=np.int32)[None, :]
        keep = (col_rank < ks[:, None]) & np.isfinite(D_work[row_arange, idx])
        R[row_arange[keep], idx[keep]] = True
        if keep_loi and n == m:
            np.fill_diagonal(R, True)
        vals_off = _valid_offdiag_values(D, theiler=theiler, symmetric=False)
        info = {
            "method": "fan",
            "target_rr": float(target_rr),
            "eps": float(np.nanmedian(D_work[row_arange[:, -1], idx[:, -1]])) if n > 0 else 0.0,
            "actual_rr_theiler": float(np.mean(R[valid_mask])) if np.any(valid_mask) else 0.0,
            "d_median": _fast_quantile_partition(vals_off, 0.5),
            "d_std": float(np.std(vals_off, dtype=np.float64)),
            "d_max": float(np.max(vals_off)),
            "frac_near_zero": float(np.mean(vals_off <= 1e-7)),
        }
        return R, info

    eps, info = select_threshold(
        D,
        target_rr=target_rr,
        method=method,
        theiler=theiler,
        value=value,
        symmetric=symmetric,
    )
    R = np.isfinite(D) & (D <= eps)
    if keep_loi and n == m:
        np.fill_diagonal(R, True)
    elif theiler > 0:
        R &= _valid_mask_2d(n, m, theiler)

    valid_vals = _valid_offdiag_values(R, theiler=theiler, symmetric=(symmetric and n == m))
    info["actual_rr_theiler"] = float(np.mean(valid_vals)) if valid_vals.size else 0.0
    info["actual_rr_full"] = float(np.mean(R)) if R.size else 0.0
    return R, info


def _run_lengths_rows(B: np.ndarray, min_len: int = 1) -> np.ndarray:
    """Extract all contiguous True run lengths across every row with zero loops."""
    if B.size == 0:
        return np.empty(0, dtype=np.int64)
    padded_cols = np.empty((B.shape[0], B.shape[1] + 1), dtype=bool)
    padded_cols[:, :-1] = B
    padded_cols[:, -1] = False
    flat = padded_cols.ravel()
    sig = np.empty(flat.size + 2, dtype=np.int8)
    sig[0] = 0
    sig[1:-1] = flat
    sig[-1] = 0
    d = np.diff(sig)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    lengths = ends - starts
    if min_len > 1:
        lengths = lengths[lengths >= min_len]
    return lengths


def _extract_diagonal_matrix(B: np.ndarray, symmetric: bool = True, theiler: int = 1) -> np.ndarray:
    """Pack masked diagonals ``|i - j| >= theiler`` as strided contiguous rows (zero loops)."""
    n, m = B.shape
    theiler = max(0, int(theiler))
    if n == 0 or m == 0:
        return np.empty((0, 0), dtype=bool)

    if symmetric and n == m:
        n_diags = m - theiler
        if n_diags <= 0:
            return np.empty((0, 0), dtype=bool)
        pad = np.zeros((n, 2 * n), dtype=bool)
        pad[:, :n] = B
        s0, s1 = pad.strides
        return as_strided(pad[:, theiler:], shape=(n_diags, n), strides=(s1, s0 + s1), writeable=False)

    # General rectangular or asymmetric matrix: pack all k in [-(n-1), m-1]
    pad_w = m + 2 * max(0, n - 1)
    pad = np.zeros((n, pad_w), dtype=bool)
    offset = max(0, n - 1)
    pad[:, offset : offset + m] = B
    s0, s1 = pad.strides
    n_diags = n + m - 1
    return as_strided(pad, shape=(n_diags, n), strides=(s1, s0 + s1), writeable=False)


def _line_entropy(lengths: np.ndarray) -> Tuple[float, float]:
    """Compute Shannon entropy H(l) and normalized entropy over line lengths."""
    if lengths.size == 0:
        return 0.0, 0.0
    _, counts = np.unique(lengths, return_counts=True)
    probs = counts.astype(np.float64) / float(counts.sum())
    probs = probs[probs > 0]
    entr = float(-np.sum(probs * np.log(probs)))
    max_bins = len(counts)
    entr_norm = float(entr / np.log(max_bins)) if max_bins > 1 else 0.0
    return entr, entr_norm


def compute_rqa(
    R: np.ndarray,
    theiler: int = 1,
    l_min: int = 2,
    v_min: int = 2,
    symmetric: Optional[bool] = None,
) -> Dict[str, float]:
    """Compute standard Marwan (2007) RQA metrics strictly excluding ``|i - j| < theiler``."""
    R_bool = np.asarray(R, dtype=bool)
    n, m = R_bool.shape
    theiler = max(0, int(theiler))
    if symmetric is None:
        symmetric = (n == m) and bool(np.array_equal(R_bool, R_bool.T))

    valid_mask = _valid_mask_2d(n, m, theiler)
    R_masked = R_bool & valid_mask if theiler > 0 else R_bool

    if symmetric and n == m:
        iu = np.triu_indices(n, k=theiler)
        rec_vals = R_bool[iu]
        n_valid = int(rec_vals.size)
        n_rec_sym = int(np.sum(rec_vals))
        rr = float(n_rec_sym / n_valid) if n_valid > 0 else 0.0
        n_rec_full = int(np.sum(R_masked))
    else:
        n_valid = int(np.sum(valid_mask))
        n_rec_full = int(np.sum(R_masked))
        n_rec_sym = n_rec_full
        rr = float(n_rec_full / n_valid) if n_valid > 0 else 0.0

    # Diagonal line statistics (zero loops via strided view)
    diag_buf = _extract_diagonal_matrix(R_masked, symmetric=symmetric, theiler=theiler)
    diag_long = _run_lengths_rows(diag_buf, min_len=l_min)
    pts_diag_denom = int(n_rec_sym if (symmetric and n == m) else n_rec_full)
    pts_diag_line = int(diag_long.sum()) if diag_long.size else 0
    det = float(pts_diag_line / pts_diag_denom) if pts_diag_denom > 0 else 0.0
    l_mean = float(diag_long.mean()) if diag_long.size else 0.0
    l_max = int(diag_long.max()) if diag_long.size else 0
    div = float(1.0 / l_max) if l_max > 0 else 0.0
    entr, entr_norm = _line_entropy(diag_long)

    # Vertical line statistics
    vert_long = _run_lengths_rows(R_masked.T, min_len=v_min)
    pts_vert_line = int(vert_long.sum()) if vert_long.size else 0
    lam = float(pts_vert_line / n_rec_full) if n_rec_full > 0 else 0.0
    tt = float(vert_long.mean()) if vert_long.size else 0.0
    v_max = int(vert_long.max()) if vert_long.size else 0
    entr_vert, _ = _line_entropy(vert_long)

    # Recurrence time T2: white vertical runs strictly between first and last recurrence in columns
    if R_masked.size > 0:
        col_has_two = np.sum(R_masked, axis=0) >= 2
        if np.any(col_has_two):
            sub = R_masked[:, col_has_two].T
            first_hit = np.argmax(sub, axis=1)
            last_hit = (n - 1) - np.argmax(sub[:, ::-1], axis=1)
            col_pos = np.arange(n, dtype=np.int32)[None, :]
            interior = (col_pos > first_hit[:, None]) & (col_pos < last_hit[:, None])
            valid_t = valid_mask[:, col_has_two].T
            t2_runs = _run_lengths_rows((~sub) & interior & valid_t, min_len=1)
            t2 = float(t2_runs.mean()) if t2_runs.size else 0.0
        else:
            t2 = 0.0
    else:
        t2 = 0.0

    ratio = float(det / rr) if rr > 1e-12 else 0.0
    return {
        "n_rows": float(n),
        "n_cols": float(m),
        "theiler": float(theiler),
        "rr": rr,
        "n_rec": float(n_rec_full),
        "det": det,
        "l_mean": l_mean,
        "l_max": float(l_max),
        "div": div,
        "entr": entr,
        "entr_norm": entr_norm,
        "lam": lam,
        "tt": tt,
        "v_max": float(v_max),
        "entr_vert": entr_vert,
        "ratio": ratio,
        "t2": t2,
        "n_diag_lines": float(diag_long.size),
        "n_vert_lines": float(vert_long.size),
    }


def detect_loop_onset(
    D: Optional[np.ndarray] = None,
    token_ids: Optional[np.ndarray] = None,
    min_period: int = 1,
    max_period: int = 128,
    min_repeats: int = 3,
    min_tail_tokens: int = 24,
    state_tol: float = 0.015,
) -> Dict[str, Any]:
    """Detect terminal exact-token or continuous-state repetition collapse."""
    if token_ids is not None:
        toks = np.asarray(token_ids).ravel()
        n = toks.size
        for p in range(min_period, min(max_period, max(1, n // min_repeats)) + 1):
            req = max(min_tail_tokens, min_repeats * p)
            if n < req + p:
                continue
            eq = toks[p:] == toks[:-p]
            rev_false = np.flatnonzero(~eq[::-1])
            tail_run = int(rev_false[0]) if rev_false.size else eq.size
            if tail_run >= req - p and tail_run >= min_tail_tokens:
                onset = max(0, n - (tail_run + p))
                return {
                    "has_loop": True,
                    "kind": "fixed_token" if p == 1 else "token_loop",
                    "onset_idx": int(onset),
                    "period": int(p),
                    "tail_len": int(n - onset),
                }

    if D is not None:
        n = D.shape[0]
        for p in range(min_period, min(max_period, max(1, n // min_repeats)) + 1):
            req = max(min_tail_tokens, min_repeats * p)
            if n < req + p:
                continue
            lag = np.diagonal(D, offset=p)
            close = np.isfinite(lag) & (lag <= state_tol)
            rev_false = np.flatnonzero(~close[::-1])
            tail_run = int(rev_false[0]) if rev_false.size else close.size
            if tail_run >= req - p and tail_run >= min_tail_tokens:
                onset = max(0, n - (tail_run + p))
                return {
                    "has_loop": True,
                    "kind": "fixed_state" if p == 1 else "state_loop",
                    "onset_idx": int(onset),
                    "period": int(p),
                    "tail_len": int(n - onset),
                }

    return {"has_loop": False, "kind": "none", "onset_idx": None, "period": None, "tail_len": 0}


def make_surrogate(
    X: np.ndarray,
    kind: str = "phase",
    seed: int = 0,
    block_size: int = 8,
) -> np.ndarray:
    """Generate multivariate surrogate trajectory preserving targeted null properties."""
    X64 = np.asarray(X, dtype=np.float64)
    n, _ = X64.shape
    rng = np.random.default_rng(seed)

    if kind == "shuffle":
        return X64[rng.permutation(n)]

    if kind == "block":
        b = max(1, int(block_size))
        blocks = [X64[i : i + b] for i in range(0, n, b)]
        order = rng.permutation(len(blocks))
        return np.vstack([blocks[k] for k in order])[:n]

    if kind == "phase":
        mu = X64.mean(axis=0, keepdims=True)
        Xc = X64 - mu
        fft = np.fft.rfft(Xc, axis=0)
        n_freq = fft.shape[0]
        phases = np.zeros(n_freq, dtype=np.float64)
        hi = n_freq - 1 if (n % 2 == 0) else n_freq
        if hi > 1:
            phases[1:hi] = rng.uniform(0.0, 2.0 * np.pi, size=hi - 1)
        rot = np.exp(1j * phases)[:, None]
        return np.fft.irfft(fft * rot, n=n, axis=0) + mu

    raise ValueError(f"Unknown surrogate kind: {kind!r}")


def compare_rps(
    D_a: np.ndarray,
    D_b: np.ndarray,
    target_rr: float = 0.05,
    theiler: int = 1,
    metric: str = "cosine",
    X_a: Optional[np.ndarray] = None,
    X_b: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare two dynamical trajectories A and B via Difference-RP, JRP, and CRP."""
    R_a, info_a = threshold_matrix(D_a, target_rr=target_rr, method="quantile", theiler=theiler)
    R_b, info_b = threshold_matrix(D_b, target_rr=target_rr, method="quantile", theiler=theiler)

    n = min(D_a.shape[0], D_b.shape[0])
    Ra = R_a[:n, :n]
    Rb = R_b[:n, :n]
    Da = D_a[:n, :n]
    Db = D_b[:n, :n]

    valid = _valid_mask_2d(n, n, theiler)
    inter = Ra & Rb
    union = Ra | Rb
    a_only = Ra & (~Rb)
    b_only = (~Ra) & Rb

    u_cnt = int(np.sum(union & valid))
    i_cnt = int(np.sum(inter & valid))
    jaccard = float(i_cnt / u_cnt) if u_cnt > 0 else 1.0

    R_diff = Ra.astype(np.int8) - Rb.astype(np.int8)
    D_diff = Da - Db

    da_off = Da[valid]
    db_off = Db[valid]
    if da_off.size > 1 and np.std(da_off) > 0 and np.std(db_off) > 0:
        dist_corr = float(np.corrcoef(da_off, db_off)[0, 1])
    else:
        dist_corr = 1.0 if np.allclose(da_off, db_off) else 0.0

    rqa_a = compute_rqa(Ra, theiler=theiler, symmetric=True)
    rqa_b = compute_rqa(Rb, theiler=theiler, symmetric=True)
    rqa_jrp = compute_rqa(inter, theiler=theiler, symmetric=True)

    out: Dict[str, Any] = {
        "R_a": Ra,
        "R_b": Rb,
        "R_diff": R_diff,
        "R_jrp": inter,
        "D_diff": D_diff,
        "info_a": info_a,
        "info_b": info_b,
        "rqa_a": rqa_a,
        "rqa_b": rqa_b,
        "rqa_jrp": rqa_jrp,
        "jaccard": jaccard,
        "frac_a_only": float(np.mean(a_only & valid)) if n > 1 else 0.0,
        "frac_b_only": float(np.mean(b_only & valid)) if n > 1 else 0.0,
        "frac_shared": float(np.mean(inter & valid)) if n > 1 else 0.0,
        "dist_corr": dist_corr,
        "mean_abs_dist_diff": float(np.mean(np.abs(da_off - db_off))) if da_off.size else 0.0,
    }

    if X_a is not None and X_b is not None:
        m = min(X_a.shape[0], X_b.shape[0])
        D_crp = pairwise_distance(X_a[:m], X_b[:m], metric=metric)
        R_crp, info_crp = threshold_matrix(
            D_crp, target_rr=target_rr, method="quantile", theiler=0, symmetric=False, keep_loi=False
        )
        rqa_crp = compute_rqa(R_crp, theiler=0, symmetric=False)
        diag_crp = np.diagonal(D_crp)
        sync_frac = float(np.mean(np.diagonal(R_crp))) if diag_crp.size else 0.0
        div_hits = np.flatnonzero(diag_crp > info_crp["eps"])
        first_div = int(div_hits[0]) if div_hits.size else -1
        out.update(
            {
                "D_crp": D_crp,
                "R_crp": R_crp,
                "info_crp": info_crp,
                "rqa_crp": rqa_crp,
                "crp_diag_sync_frac": sync_frac,
                "crp_diag_first_div": first_div,
                "crp_diag_dist": diag_crp.astype(np.float32),
            }
        )

    return out
