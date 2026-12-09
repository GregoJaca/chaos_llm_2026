"""Load the compact phase-2 summaries extracted on the GPU hosts.

The extractor (scripts/phase2/extract_phase2.py) writes, per host,
results/phase2_summary/<host>.{npz,json}.  Ids are prefixed with the host here so
the two machines can be merged without collisions.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_DIR = os.path.join(HERE, "results", "phase2_summary")
sys.path.insert(0, os.path.join(HERE, "analysis_update"))

from pub_style import CANONICAL_MODELS, MODEL_COL, apply_pub_style, plt  # noqa: E402,F401

TAGS = {
    "DeepSeek-1.5B": "ds15", "Qwen2.5-3B": "qwen25", "Qwen3-4B": "qwen34",
    "Qwen3.5-2B": "qwen35", "Qwen3.5-9B": "qwen35_9b", "Phi-4-mini": "phi",
    "DeepSeek-14B": "ds14", "Qwen3-14B": "qwen314", "Phi-4": "phi4",
    "Mamba-130m": "mamba", "Pythia-410m": "pythia", "randQwen": "randqwen",
}
NAME = {v: k for k, v in TAGS.items()}
MODELS = [TAGS[n] for n in CANONICAL_MODELS]

MODE_LABEL = {"ar": "independent AR", "loop": "closed loop",
              "replay_loop": "matched replay", "replay_ar": "AR-orbit replay",
              "crn": "CRN sampling", "tf": "teacher forced"}
MODE_COL = {"ar": "#1f77b4", "loop": "#d62728", "replay_loop": "#2ca02c",
            "replay_ar": "#7f7f7f", "crn": "#9467bd", "tf": "#8c564b"}
MODE_LS = {"ar": "-", "loop": "-", "replay_loop": "--", "replay_ar": ":",
           "crn": "-.", "tf": "-"}


def _run_sig(m):
    """Identity of a run independent of which host it was extracted on."""
    p = str(m.get("path", "")).replace("\\", "/")
    if "results/" in p:
        p = p[p.index("results/"):]
    return p or m.get("key", "")


class Summary:
    def __init__(self, root=SUMMARY_DIR):
        self.metas = {}
        self.arrs = {}
        for p in sorted(glob.glob(os.path.join(root, "*.json"))):
            host = os.path.splitext(os.path.basename(p))[0]
            m = json.load(open(p))
            for k, v in m.items():
                v = dict(v)
                v["host"] = host
                v["key"] = host + ":" + k
                self.metas[host + ":" + k] = v
        for p in sorted(glob.glob(os.path.join(root, "*.npz"))):
            host = os.path.splitext(os.path.basename(p))[0]
            z = np.load(p, allow_pickle=True)
            for k in z.files:
                self.arrs[host + ":" + k] = z[k]

    # ------------------------------------------------------------------ runs
    def runs(self, model=None, prompt=None, kind=None, temp=None, mult=None,
             long=None, extra=None, source=None, host=None, chunk=None, pair=False):
        out = []
        want = dict(model=model, prompt=prompt, kind=kind, temp=temp, mult=mult,
                    long=long, extra=extra, source=source, host=host, chunk=chunk)
        for key, m in self.metas.items():
            if ("pair" in m) != pair:
                continue
            ok = True
            for f, v in want.items():
                if v is None:
                    continue
                if f == "extra":
                    val = m.get("extra", "")
                    if not val and v:
                        val = "k512" if "/k512/" in m.get("path", "") else ""
                    if val != v:
                        ok = False
                        break
                elif m.get(f) != v:
                    ok = False
                    break
            if ok:
                out.append(m)
        return out

    def arr(self, m, field):
        k = m["key"] + "|" + field
        if isinstance(m, str):
            k = m + "|" + field
        return self.arrs.get(k)

    def pooled(self, field, **kw):
        """Concatenate a per-direction field over all chunks of a run family."""
        ms = sorted(self.runs(**kw), key=lambda m: (m.get("chunk", 0), m.get("host", "")))
        if not ms:
            return None, []
        vals = []
        seen = set()
        for m in ms:
            a = self.arr(m, field)
            if a is None:
                continue
            # a run can be present on both hosts; dedupe by its repo-relative
            # path.  Chunk index alone is not unique: different campaigns
            # (rsweep, long2, phase2) reuse k1, k2, ... for distinct runs.
            sig = _run_sig(m)
            if sig in seen:
                continue
            seen.add(sig)
            vals.append(np.asarray(a))
        if not vals:
            return None, ms
        return np.concatenate(vals), ms

    def curve(self, field="a_dir", **kw):
        """Pool per-direction / per-layer curves across chunks -> median bands.

        Time series from different chunks can differ in length (e.g. a 1600 and
        a 3000-token run); the trailing axis is truncated to the shortest.  A
        layer-resolved field (one row per saved layer) is stacked and reduced
        across chunks, everything else is concatenated along the direction axis.
        """
        ms = sorted(self.runs(**kw), key=lambda m: (m.get("chunk", 0), m.get("host", "")))
        arrays, seen = [], set()
        for m in ms:
            a = self.arr(m, field)
            if a is None:
                continue
            sig = _run_sig(m)
            if sig in seen:
                continue
            seen.add(sig)
            arrays.append(np.asarray(a))
        if not arrays:
            return None, ms
        T = min(a.shape[-1] for a in arrays)
        arrays = [a[..., :T] for a in arrays]
        with np.errstate(all="ignore"):
            if arrays[0].ndim == 1 or field == "a_layers":
                # one time series per chunk: reduce across chunks
                A = np.stack(arrays)
            else:
                # per-direction curves: pool the directions
                A = np.concatenate(arrays, axis=0)
            return (np.nanmedian(A, 0), np.nanpercentile(A, 25, 0),
                    np.nanpercentile(A, 75, 0)), ms

    def pairs(self, label=None, model=None, prompt=None, temp=None, mult=None,
              long=None, paired=None):
        out = []
        for m in self.runs(pair=True, model=model, prompt=prompt, temp=temp,
                           mult=mult, long=long):
            if label is not None and m.get("pair") != label:
                continue
            if paired is not None and m.get("paired") != int(paired):
                continue
            out.append(m)
        return out

    def has(self, **kw):
        return bool(self.runs(**kw))

    def fit_ok(self, m):
        """Reject saturation fits that hit the optimizer bounds."""
        L, tau = self.arr(m, "fit_L"), self.arr(m, "fit_tau")
        if L is None or tau is None:
            return False
        L, tau = float(L), float(tau)
        return bool(np.isfinite(L) and np.isfinite(tau)
                    and 0 < L < 50 and 1 < tau < 2e4)

    def pair_fits(self, ms):
        return [m for m in ms if self.fit_ok(m)]


def frac_diverged(onset):
    if onset is None or len(onset) == 0:
        return np.nan
    return float((np.asarray(onset) >= 0).mean())


def survival(onset, tmax=None):
    onset = np.asarray(onset)
    tmax = tmax or (int(onset.max()) + 1 if (onset >= 0).any() else 1)
    t = np.arange(tmax + 1)
    S = np.array([(onset < 0) | (onset > tt) for tt in t]).mean(1)
    return t, S


def sat(tt, L, tau):
    return L * (1.0 - np.exp(-tt / tau))


def fit_sat(t, y):
    """Fit L(t)=L_inf(1-exp(-t/tau)); returns L_inf, tau, R^2."""
    from scipy.optimize import curve_fit
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    sel = (t >= 1) & np.isfinite(y)
    if sel.sum() < 10:
        return np.nan, np.nan, np.nan
    try:
        popt, _ = curve_fit(sat, t[sel], y[sel],
                           p0=[max(float(y[sel][-1]), 0.5), 50.0],
                           bounds=([0.0, 0.5], [60.0, 1e5]), maxfev=40000)
        pred = sat(t[sel], *popt)
        ss = float(np.sum((y[sel] - y[sel].mean()) ** 2))
        r2 = 1 - float(np.sum((y[sel] - pred) ** 2)) / ss if ss > 0 else np.nan
        return float(popt[0]), float(popt[1]), r2
    except Exception:
        return np.nan, np.nan, np.nan


def med_curve(curves):
    curves = [c for c in curves if c is not None and len(c)]
    if not curves:
        return None
    L = max(len(c) for c in curves)
    A = np.full((len(curves), L), np.nan)
    for i, c in enumerate(curves):
        A[i, :len(c)] = c
    with np.errstate(all="ignore"):
        return np.nanmedian(A, 0)


def resolve(D, pair_meta, rid):
    """Map an unprefixed run id inside a pair to its host-prefixed key."""
    host = pair_meta.get("host", "")
    cands = [rid]
    cands += [k.split(":", 1)[1] for k in D.metas
              if k.startswith(host + ":" + rid + "@")]
    for c in cands:
        m = D.metas.get(host + ":" + c)
        if m is not None:
            return m
    return None


FIGDIR = os.path.join(HERE, "_tmp", "phase2_figs")


def save(fig, name, dpi=170):
    os.makedirs(FIGDIR, exist_ok=True)
    p = os.path.join(FIGDIR, name)
    fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)
    return p

