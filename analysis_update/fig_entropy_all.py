"""Generate entropy-vs-margin and entropy-ECDF figures across all 12 models."""
import os
import sys
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from looputil import TAGS, LEGACY
from style import plt, save


def H2(m):
    p = 1.0 / (1.0 + np.exp(-np.clip(m, -50, 50)))
    return -p * np.log(p + 1e-300) - (1.0 - p) * np.log(1.0 - p + 1e-300)


MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]


def gather_entropy(name):
    tags = [TAGS[name]]
    if name in LEGACY:
        tags.append(LEGACY[name])
    paths = []
    for root in ("results/longloop", "results/longloop_v3b", "results/softloop", "results_big/softloop"):
        for tg in tags:
            paths.extend(glob.glob(os.path.join(HERE, root, tg, "**", "softloop.npz"), recursive=True))
    ms, hs = [], []
    seen = set()
    for p in sorted(paths):
        norm = os.path.normpath(p)
        if "replay" in norm.split(os.sep) or "crn" in norm.split(os.sep) or "ind" in norm.split(os.sep):
            continue
        if norm in seen:
            continue
        seen.add(norm)
        try:
            z = np.load(p, allow_pickle=True)
            if "m_ref" not in z.files or "ent_ref" not in z.files:
                continue
            m = z["m_ref"].astype(float)
            h = z["ent_ref"].astype(float)
            ok = np.isfinite(m) & np.isfinite(h) & (m >= 0)
            if ok.any():
                ms.append(m[ok])
                hs.append(h[ok])
        except Exception:
            continue
    if not ms:
        return None, None
    return np.concatenate(ms), np.concatenate(hs)


D = {}
for n in MODELS:
    m, h = gather_entropy(n)
    if m is not None:
        D[n] = (m, h)
        print(f"{n:14s} n={len(m):6d}  H_med={np.median(h):.3f}  frac(H<0.1)={np.mean(h < 0.1):.3f}")

# 1. 3x4 per-model scatter: H vs logit margin m_t
fig, axes = plt.subplots(3, 4, figsize=(16.2, 10.6))
mm = np.linspace(0, 15, 300)
for ax, n in zip(axes.flat, MODELS):
    if n not in D:
        ax.axis("off")
        continue
    m, h = D[n]
    step = max(1, len(m) // 4000)
    idx = np.arange(0, len(m), step)
    ax.scatter(m[idx], h[idx] + 1e-4, s=3, alpha=0.25, color=COL[n])
    ax.plot(mm, H2(mm) + 1e-4, "k--", lw=1.2, label=r"$H_2(m)$")
    ax.set_yscale("log")
    ax.set_xlim(-0.5, min(26.0, max(12.0, np.percentile(m, 99.5) * 1.05)))
    ax.set_ylim(8e-5, 25.0)
    ax.set_title(f"{n} (med $H$={np.median(h):.2f})", fontsize=8.8)
    ax.set_xlabel(r"$m_t = z_{(1)} - z_{(2)}$ (nats)", fontsize=7.4)
    ax.set_ylabel(r"$H$ at $T=1$ (nats)", fontsize=7.4)
    ax.legend(fontsize=6.4, loc="upper right")
    ax.grid(True, which="both", alpha=0.25)

fig.suptitle(r"Softmax entropy $H$ at $T=1$ vs top-two logit margin $m_t$, all models and controls", fontsize=11.4)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "fig_entropy_all_grid.png")

# 2. Combined complementary ECDF P(H > x) across all 12 models
fig, ax = plt.subplots(figsize=(10.8, 5.2))
for n in MODELS:
    if n not in D:
        continue
    h = D[n][1]
    x = np.sort(h) + 1e-5
    y = 1.0 - np.arange(len(x)) / len(x)
    ls = "--" if n in ("Mamba-130m", "Pythia-410m", "randQwen") else "-"
    ax.plot(x, y, color=COL[n], lw=1.5, ls=ls, label=f"{n} (med {np.median(h):.2f})")
ax.axvline(np.log(151936), color="k", ls=":", lw=1.1, label=r"$\log V_{\rm Qwen}=11.93$")
ax.set_xscale("log")
ax.set_xlabel(r"entropy $H$ at $T=1$ (nats, log scale)")
ax.set_ylabel(r"$P(H > x)$")
ax.set_title(r"Entropy distribution across all 12 models: trained models are concentrated, random control sits near $\log V$", loc="left")
ax.legend(fontsize=7.2, ncol=2)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "fig_entropy_ecdf_all.png")
