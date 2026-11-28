"""The loop response in *absolute* units: ||dh_t|| / r instead of ||dh_t||/||dh_1||.

Why: dividing by ||dh_1|| makes every curve start at 1 and hides how large the
first step already is (that is what made 'independent' look flat). Dividing by the
perturbation radius r gives the actual gain per unit of injected perturbation, so
the soft loop, CRN and replay are on the same absolute scale.

Files are new (pack_loop_rnorm*), the ||dh_t||/||dh_1|| figures are untouched.
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from looputil import TAGS, pairs
from style import plt, save

MODELS = [("DeepSeek-1.5B", "ds15"), ("Qwen2.5-3B", "qwen25"), ("Qwen3-4B", "qwen34"),
          ("Qwen3.5-2B", "qwen35"), ("Phi-4-mini", "phi"), ("Mamba-130m", "mamba"),
          ("Pythia-410m", "pythia"), ("randQwen", "randqwen")]
MODES = [("loop", "#d62728", "soft (mean)"), ("crn", "#1f77b4", "CRN (shared token)"),
         ("replay", "#2ca02c", "replay (frozen orbit)")]


def meta_of(pl):
    d = os.path.dirname(pl)
    for cand in (d, os.path.dirname(d)):
        m = os.path.join(cand, "meta.json")
        if os.path.exists(m):
            return json.load(open(m))
    return {}


def gather_raw(tag, mode):
    """median over directions of ||dh_t|| (absolute), pooled over chunks of one root"""
    import glob
    best = None
    for root in ("results/longloop_v4", "results/longloop_v3b", "results/longloop"):
        files, r = [], None
        for d in glob.glob(os.path.join(HERE, root, tag, "*")):
            cand = [d] if os.path.basename(d) in ("T1.0", "p1") else [d]
            for c in cand:
                sub = os.path.join(c, mode, "softloop.npz") if os.path.isdir(os.path.join(c, mode)) \
                    else os.path.join(c, "softloop.npz")
                if os.path.exists(sub):
                    files.append(sub)
                    r = meta_of(sub).get("r", r)
            for c in glob.glob(os.path.join(d, "*")):
                sub = os.path.join(c, mode, "softloop.npz")
                if os.path.exists(sub):
                    files.append(sub)
                    r = meta_of(sub).get("r", r)
        files = sorted(set(files))
        if files and r:
            n = sum(np.load(f, allow_pickle=True)["dh"].shape[0] for f in files)
            if best is None or n > best[0]:
                best = (n, files, r)
    if best is None:
        return None, None, None
    n, files, r = best
    arrs = [np.load(f, allow_pickle=True)["dh"][:, -1, :].astype(float) for f in files]
    L = max(a.shape[1] for a in arrs)
    out = np.full((sum(a.shape[0] for a in arrs), L), np.nan)
    i = 0
    for a in arrs:
        out[i:i + a.shape[0], :a.shape[1]] = a
        i += a.shape[0]
    return out, r, n


fig, axes = plt.subplots(2, 4, figsize=(16.6, 7.4))
summary = {}
for ax, (name, tag) in zip(axes.flat, MODELS):
    drew = False
    soft_len = None
    for mode, c, lab in MODES:
        if mode == "loop":
            a0, r0, _n0 = gather_raw(tag, "loop")
            soft_len = None if a0 is None else a0.shape[1]
    for mode, c, lab in MODES:
        a, r, n = gather_raw(tag, mode)
        if a is None:
            continue
        if soft_len:
            a = a[:, :soft_len]
        m = np.nanmedian(a, axis=0) / r
        lo = np.nanpercentile(a, 25, axis=0) / r
        hi = np.nanpercentile(a, 75, axis=0) / r
        t = np.arange(len(m))
        ax.fill_between(t[1:], np.maximum(lo[1:], 1e-6), hi[1:], color=c, alpha=0.10, lw=0)
        ax.plot(t[1:], np.maximum(m[1:], 1e-6), color=c, lw=1.3, label=f"{lab} ({n} dirs)")
        summary.setdefault(name, {})[mode] = dict(gain_end=float(m[-1]),
                                                  gain_max=float(np.nanmax(m)), n=int(n), r=float(r))
        drew = True
    if not drew:
        ax.axis("off"); continue
    ax.set_yscale("log")
    ax.set_xlabel("step $t$", fontsize=7.2)
    ax.set_ylabel(r"$\|\delta h_t\|/r$  (absolute gain)", fontsize=7.2)
    ax.set_title(name, fontsize=8.8)
    ax.legend(fontsize=5.8); ax.grid(True, which="both", alpha=0.25)
for j in range(len(MODELS), 8):
    axes.flat[j].axis("off")
fig.suptitle(r"Absolute gain $\|\delta h_t\|/r$: soft mean feedback vs CRN vs replay (no normalisation by $t$=1)", fontsize=11.2)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "pack_loop_rnorm.png")

fig, ax = plt.subplots(figsize=(12.2, 4.8))
names = [n for n, _ in MODELS if n in summary]
x = np.arange(len(names))
for j, (mode, c, lab) in enumerate(MODES):
    vals = [summary[n].get(mode, {}).get("gain_end", np.nan) for n in names]
    ax.bar(x + (j - 1) * 0.26, vals, width=0.25, color=c, label=lab)
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.4)
ax.set_ylabel(r"$\|\delta h_T\|/r$ at the end of the run")
ax.set_title("End-of-run absolute gain per unit perturbation (log)", loc="left")
ax.legend(fontsize=7.4); ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
save(fig, "pack_loop_rnorm_bars.png")
json.dump(summary, open(os.path.join(HERE, "analysis_update", "pack_loop_rnorm.json"), "w"), indent=1)
for n in names:
    print(n, {m: round(v["gain_end"], 1) for m, v in summary[n].items()})
