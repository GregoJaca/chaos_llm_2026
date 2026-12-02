"""Long-horizon discovery + divergence statistics for the independent-AR campaign.

The campaign lives in results/long2/<tag>/p1/:
    T0/argmax/k*/softloop.npz    independent autoregressive (argmax feedback)
    T1.0/loop/k*/softloop.npz    closed soft loop (T=1)
    T1.0/replay/k*/softloop.npz  replay of the argmax reference trajectory
    TF/a1.npz                    teacher-forced (run_a1_long)

Older campaigns (results/longloop_argmax, longloop_v4, longtf_128, ...) are used
as a fallback so the figures still build while a new run is in flight.
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AR_ROOTS = ["results/long2", "results/longloop_argmax"]
LOOP_ROOTS = ["results/long2", "results/longloop_v4", "results/longloop_v3"]
TF_ROOTS = ["results/long2", "results/longtf_128", "results/window_law", "results/longtf"]

# set LONG2_ONLY=1 to use only the new long2 campaign (no fallback to older,
# shorter/incomplete campaigns)
if os.environ.get("LONG2_ONLY") == "1":
    AR_ROOTS = AR_ROOTS[:1]
    LOOP_ROOTS = LOOP_ROOTS[:1]
    TF_ROOTS = TF_ROOTS[:1]


def _rel(*parts):
    return os.path.join(HERE, *parts)


def _chunks(paths):
    out = []
    for p in paths:
        out.extend(sorted(glob.glob(p)))
    return sorted(set(out))


def _load_chunks(paths, layers=None):
    """Concatenate per-chunk npz files along the direction axis."""
    dhs, trs, metas = [], [], []
    m_ref = None
    for i, p in enumerate(paths):
        z = np.load(p, allow_pickle=True)
        dh = z["dh"].astype(float)
        if "top1_rows" in z:
            # every chunk carries its own unperturbed reference row 0; keep it
            # only once (from the first chunk) so it is not counted as a direction
            tr = z["top1_rows"]
            trs.append(tr if i == 0 else tr[1:])
        if m_ref is None and "m_ref" in z:
            m_ref = z["m_ref"].astype(float)
        dhs.append(dh)
        mp = os.path.join(os.path.dirname(p), "meta.json")
        metas.append(json.load(open(mp)) if os.path.exists(mp) else {})
    if not dhs:
        return None
    n = min(d.shape[-1] for d in dhs)
    dh = np.concatenate([d[..., :n] for d in dhs], axis=0)
    tr = np.concatenate([t[..., :n] for t in trs], axis=0) if trs else None
    m0 = metas[0]
    lay = list(m0.get("layers") or range(dh.shape[1]))
    if len(lay) != dh.shape[1]:
        lay = list(range(dh.shape[1]))
    return dict(dh=dh, top1_rows=tr, m_ref=m_ref, layers=lay, r=m0.get("r", np.nan),
                dirs=dh.shape[0], T=dh.shape[-1], paths=paths, meta=m0)


def load_ar(tag):
    for root in AR_ROOTS:
        paths = _chunks([
            _rel(root, tag, "p1", "T0", "argmax", "k*", "softloop.npz"),
            _rel(root, tag, "T0", "k*", "softloop.npz"),
        ])
        if paths:
            return _load_chunks(paths)
    return None


def load_loop(tag, mode="loop", T="T1.0"):
    for root in LOOP_ROOTS:
        paths = _chunks([
            _rel(root, tag, "p1", T, mode, "k*", "softloop.npz"),   # long2 campaign
            _rel(root, tag, "p1", T, "k*", mode, "softloop.npz"),   # older layout
            _rel(root, tag, "p1", "k*", mode, "softloop.npz"),
        ])
        if paths:
            return _load_chunks(paths)
    return None


def load_tf(tag):
    for root in TF_ROOTS:
        for rel in [(tag, "p1", "TF", "a1.npz"), (tag, "a1.npz")]:
            p = _rel(root, *rel)
            if os.path.exists(p):
                z = np.load(p, allow_pickle=True)
                lay = z["layers"].astype(int).tolist()
                return dict(dh=z["dh_norm"][0].astype(float), top1_rows=None,
                            layers=lay, r=float(z["radii"][0]),
                            dirs=z["dh_norm"].shape[1], T=z["dh_norm"].shape[-1])
    return None


def div_stats(tr, sustain=50, frac=0.5):
    """Per-direction divergence times from the token stream.

    first[k]   : first token where direction k differs from row 0 (-1: never)
    sustained[k]: first index of a 50-token window that is at least half
                  different (-1: never) -- ignores one-token tie flips that
                  immediately re-converge.
    """
    B, T = tr.shape
    first = np.full(B - 1, -1, dtype=int)
    sus = np.full(B - 1, -1, dtype=int)
    ham = np.zeros(B - 1)
    for k in range(1, B):
        neq = tr[k] != tr[0]
        ham[k - 1] = neq.mean()
        idx = np.nonzero(neq)[0]
        if idx.size:
            first[k - 1] = int(idx[0])
        # windows of `sustain` tokens that are at least `frac` different
        w = np.convolve(neq.astype(np.int16), np.ones(sustain, np.int16), "valid")
        hit = np.nonzero(w >= frac * sustain)[0]
        if hit.size:
            sus[k - 1] = int(hit[0])
    # onset: first differing token, restricted to directions that eventually
    # diverge persistently (a one-off tie flip that re-converges is not counted)
    onset = np.where(sus >= 0, first, -1)
    return dict(first=first, sustained=sus, onset=onset, ham=ham)

def summary(d, thresh=None, metric="onset"):
    """Fraction diverged / median time for a loaded run.

    metric="onset" (default) counts a direction as diverged only if its token
    stream eventually differs from the reference on a majority of a 50-token
    window, and reports its *first* differing token.  One-off flips that
    re-converge (e.g. fp16 ties, or a near-tie that does not feed back) are not
    counted.  metric="first" counts any single differing token.
    """
    if d is None:
        return None
    s = dict(r=d["r"], dirs=d["dirs"], T=d["T"])
    tr = d.get("top1_rows")
    if tr is not None:
        st = div_stats(tr)
        lim = thresh or tr.shape[1]
        fd = st[metric]
        ok = (fd >= 0) & (fd < lim)
        s.update(metric=metric,
                 frac=float(ok.mean()),
                 frac_first=float((st["first"] >= 0).mean()),
                 median=float(np.median(fd[ok])) if ok.any() else np.nan,
                 p10=float(np.percentile(fd[ok], 10)) if ok.any() else np.nan,
                 p90=float(np.percentile(fd[ok], 90)) if ok.any() else np.nan,
                 ham=float(st["ham"].mean()))
    # response at the end of the horizon, median over directions, last layer
    dh = d["dh"][:, -1, :]
    s["a_end"] = float(np.median(dh[:, -1]))
    s["a_end_log10"] = float(np.log10(max(s["a_end"], 1e-12)))
    # is divergence triggered at low-margin (near-tie) reference tokens?
    if tr is not None and d.get("m_ref") is not None:
        m = d["m_ref"]
        on = div_stats(tr)["onset"]
        ok = (on >= 0) & (on < len(m))
        if ok.any():
            s["m_onset"] = float(np.median(m[on[ok]]))
            s["m_all"] = float(np.median(m))
    return s
