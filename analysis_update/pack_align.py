"""Do perturbations align with the expanding directions as they propagate?

For each layer l we have (from run_topk.py)
    U_l          top-k left singular subspace of the block Jacobian J_l
    align[l,d,k] fraction of the perturbation of direction d at layer l that lies
                 inside span(U_l[:k])           (1 = perfectly aligned)
    norms[l,d]   ||delta h_l|| for direction d
    sig[l,i]     sigma_i(J_l)

The expanding directions of block l are U_l, so the question is:
  (i)  is align(l) above the chance level sqrt(k/D)?
  (ii) does a perturbation that is more aligned at layer l grow more from l to l+1?
  (iii) does the alignment drift with depth (perturbations migrating into / out of
        the expanding subspace)?

Significance: Spearman rho over (layer, direction) pairs, with a permutation test
that shuffles align *within each layer* (so the layer structure is preserved).
"""
import os
import sys
import glob
import json
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from style import plt, save

D_HID = {"ds15": 1536, "qwen25": 2048, "qwen34": 2560, "qwen35": 2048,
         "phi": 3072, "mamba": 768, "pythia": 1024, "randqwen": 1536,
         "qwen314": 5120, "ds14": 5120, "phi4": 5120, "qwen35_9b": 4096}
NAME = {"ds15": "DeepSeek-1.5B", "qwen25": "Qwen2.5-3B", "qwen34": "Qwen3-4B",
        "qwen35": "Qwen3.5-2B", "phi": "Phi-4-mini", "mamba": "Mamba-130m",
        "pythia": "Pythia-410m", "randqwen": "randQwen",
        "qwen314": "Qwen3-14B", "ds14": "DeepSeek-14B", "phi4": "Phi-4",
        "qwen35_9b": "Qwen3.5-9B"}
ORDER = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "qwen314", "ds14", "phi4",
         "mamba", "pythia", "randqwen"]

D = {}
for tag in ORDER:
    p = os.path.join(HERE, "results/update", f"topk_{tag}", "topk.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p, allow_pickle=True)
    if "norms" not in z.files:
        print("old probe (no norms):", tag); continue
    D[tag] = dict(align=z["align"].astype(float), norms=z["norms"].astype(float),
                  sig=z["sig"].astype(float), hnorm=z["hnorm"].astype(float),
                  theta=z["theta"].astype(float) if "theta" in z.files else None,
                  D=D_HID.get(tag, 1536))
print("models with alignment data:", [NAME.get(t, t) for t in D])
if not D:
    raise SystemExit("no alignment data yet")

KS = [1, 3, 10]

# ---------------------------------------------------------------- (i) alignment level + depth trend
fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8))
for ax, kk in zip(axes, KS):
    for tag, d in D.items():
        al = d["align"][:, :, :, KS.index(kk)]           # (tok, layer, dir)
        m = np.nanmedian(al, axis=(0, 2))
        x = np.arange(len(m)) / max(len(m) - 1, 1)
        ax.plot(x, m, "-", lw=1.2, color=COL.get(NAME.get(tag, tag), "gray"),
                label=NAME.get(tag, tag))
    chance = np.sqrt(kk / np.median([d["D"] for d in D.values()]))
    ax.axhline(chance, color="k", ls="--", lw=1.0, label=f"chance $\\sqrt{{k/D}}$")
    ax.set_xlabel("normalized depth")
    ax.set_ylabel(f"fraction of $\\delta h_\\ell$ in top-{kk} subspace")
    ax.set_title(f"({chr(97 + KS.index(kk))}) $k$={kk}", loc="left")
    ax.legend(fontsize=5.4, ncol=2); ax.grid(alpha=0.3)
fig.suptitle("Alignment of the actual perturbation with the expanding directions of each block", fontsize=11.2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "pack_align_levels.png")

# ---------------------------------------------------------------- (ii) alignment predicts growth
rows = []
for tag, d in D.items():
    al = d["align"]            # (tok, layer, dir, k)
    nm = d["norms"]            # (tok, layer, dir)
    growth = np.full_like(nm, np.nan)
    growth[:, :-1, :] = nm[:, 1:, :] / np.maximum(nm[:, :-1, :], 1e-30)
    for kk in KS:
        a = al[:, :-1, :, KS.index(kk)].ravel()
        g = np.log(np.maximum(growth[:, :-1, :].ravel(), 1e-30))
        ok = np.isfinite(a) & np.isfinite(g)
        if ok.sum() < 50:
            continue
        rho = stats.spearmanr(a[ok], g[ok]).statistic
        # permutation test within layers
        rng = np.random.default_rng(0)
        layer_idx = np.repeat(np.arange(al.shape[1] - 1), al.shape[0] * al.shape[2])
        layer_idx = layer_idx[ok]
        a_ok = a[ok]
        null = []
        for _ in range(500):
            ap = a_ok.copy()
            for l in np.unique(layer_idx):
                m = layer_idx == l
                ap[m] = rng.permutation(ap[m])
            null.append(stats.spearmanr(ap, g[ok]).statistic)
        null = np.array(null)
        p = float((np.abs(null) >= abs(rho)).mean())
        rows.append(dict(model=NAME.get(tag, tag), k=kk, rho=float(rho), p=p,
                         n=int(ok.sum())))
print("\n%(model)-14s %(k)2s %(rho)8s %(p)8s %(n)7s" % dict(model="model", k="k", rho="rho", p="p", n="n"))
for r in rows:
    print("%(model)-14s %(k)2d %(rho)8.3f %(p)8.3f %(n)7d" % r)

fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
ax = axes[0]
ks = KS
names = sorted(set(r["model"] for r in rows), key=lambda n: -max(
    [r["rho"] for r in rows if r["model"] == n and r["k"] == 1] or [0]))
x = np.arange(len(names))
for j, kk in enumerate(ks):
    vals = [next((r["rho"] for r in rows if r["model"] == n and r["k"] == kk), np.nan) for n in names]
    ax.bar(x + (j - 1) * 0.26, vals, width=0.24, label=f"$k$={kk}")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.2)
ax.set_ylabel(r"Spearman $\rho$ (alignment vs growth)")
ax.set_title("(a) Does alignment predict the next layer's growth?", loc="left")
ax.legend(fontsize=7.2); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
for tag, d in D.items():
    al = d["align"][:, :, :, 0].mean(axis=2)       # k=1, mean over directions
    m = np.nanmedian(al, axis=0)
    lay = np.arange(len(m))
    if len(m) < 3:
        continue
    rho = stats.spearmanr(lay, m).statistic
    ax.plot(lay / max(lay[-1], 1), m, "-o", ms=3, lw=1.2,
            color=COL.get(NAME.get(tag, tag), "gray"),
            label=f"{NAME.get(tag, tag)} ($\\rho$={rho:+.2f})")
ax.set_xlabel("normalized depth")
ax.set_ylabel("median alignment with top-1 direction")
ax.set_title("(b) Does the perturbation migrate into the top direction?", loc="left")
ax.legend(fontsize=5.6, ncol=2); ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "pack_align_growth.png")

json.dump(rows, open(os.path.join(HERE, "analysis_update", "pack_align.json"), "w"), indent=1)
