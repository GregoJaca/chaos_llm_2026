"""Do perturbations align with the expanding directions as they propagate?

Data from run_topk.py, per layer l:
    U_l          top-k left singular subspace of the block Jacobian J_l
    align[l,d,k] fraction of direction d's perturbation at layer l inside span(U_l[:k])
    norms[l,d]   ||delta h_l||
    sig[l,i]     sigma_i(J_l)

Conventions: the probe stores align at index (k-1), i.e. k=1 -> 0, k=3 -> 2, k=10 -> 9.

Three questions:
  (i)   is the alignment above the chance level for a random direction?
        chance = E||P_k u|| for a random unit u in R^D = sqrt(k/D); we also build the
        exact null by simulation and report a z-score;
  (ii)  does alignment at layer l predict the growth from l to l+1?  (Spearman rho,
        permutation test that shuffles within layers);
  (iii) does the alignment drift with depth?
"""
import os
import sys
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
KIDX = {1: 0, 3: 2, 10: 9}

D = {}
for tag in ORDER:
    p = os.path.join(HERE, "results/update", f"topk_{tag}", "topk.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p, allow_pickle=True)
    if "norms" not in z.files:
        continue
    kk = z["align"].shape[-1]
    D[tag] = dict(align=z["align"].astype(float), norms=z["norms"].astype(float),
                  sig=z["sig"].astype(float), hnorm=z["hnorm"].astype(float),
                  theta=z["theta"].astype(float) if "theta" in z.files else None,
                  k=kk, D=D_HID.get(tag, 1536))
print("models:", [NAME.get(t, t) for t in D])


def null_align(k, dim, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.normal(size=(dim, k)))[0]
    V = rng.normal(size=(n, dim))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return np.linalg.norm(V @ U, axis=1)


# ---------------------------------------------------------------- (i) level vs chance
fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9))
stats_rows = []
for ax, kk in zip(axes, [1, 3, 10]):
    idx = KIDX[kk]
    for tag, d in D.items():
        if idx >= d["align"].shape[-1]:
            continue
        al = d["align"][:, :, :, idx]
        m = np.nanmedian(al, axis=(0, 2))
        x = np.arange(len(m)) / max(len(m) - 1, 1)
        ax.plot(x, m, "-", lw=1.2, color=COL.get(NAME.get(tag, tag), "gray"),
                label=NAME.get(tag, tag))
        meas = np.nanmean(al)
        try:
            nl = null_align(kk, d["D"])
        except Exception:
            continue
        zsc = (meas - nl.mean()) / (nl.std() / np.sqrt(al.size))
        stats_rows.append(dict(model=NAME.get(tag, tag), k=kk, measured=float(meas),
                               chance=float(nl.mean()), ratio=float(meas / nl.mean()),
                               z=float(zsc), n=int(al.size)))
    nl = null_align(kk, 2048)
    ax.axhline(nl.mean(), color="k", ls="--", lw=1.0,
               label=r"chance $\sqrt{k/D}$ (D=2048)")
    ax.set_xlabel("normalized depth")
    ax.set_ylabel(f"fraction of $\\delta h_\\ell$ in top-{kk}")
    ax.set_title(f"({chr(97 + [1,3,10].index(kk))}) $k$={kk}", loc="left")
    ax.legend(fontsize=5.2, ncol=2); ax.grid(alpha=0.3)
fig.suptitle("Is the perturbation aligned with the expanding directions? (dashed = chance level)", fontsize=11.2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "pack_align_levels.png")

print("\n%(model)-14s %(k)2s %(measured)9s %(chance)8s %(ratio)6s %(z)8s" % dict(
    model="model", k="k", measured="measured", chance="chance", ratio="ratio", z="z"))
for r in stats_rows:
    print("%(model)-14s %(k)2d %(measured)9.4f %(chance)8.4f %(ratio)6.2f %(z)8.1f" % r)

# ---------------------------------------------------------------- (ii) alignment predicts growth
rows = []
for tag, d in D.items():
    al = d["align"]; nm = d["norms"]
    growth = np.full_like(nm, np.nan)
    growth[:, :-1, :] = nm[:, 1:, :] / np.maximum(nm[:, :-1, :], 1e-30)
    lg = np.log(np.maximum(growth[:, :-1, :], 1e-30))
    for kk in [1, 3, 10]:
        idx = KIDX[kk]
        if idx >= al.shape[-1]:
            continue
        a = al[:, :-1, :, idx]
        ok = np.isfinite(a) & np.isfinite(lg) & (nm[:, :-1, :] > 0)
        if ok.sum() < 100:
            continue
        rho = stats.spearmanr(a[ok], lg[ok]).statistic
        rng = np.random.default_rng(0)
        a_ok = a[ok].copy(); g_ok = lg[ok]
        layer_idx = np.broadcast_to(np.arange(a.shape[1])[None, :, None], a.shape)[ok]
        null = []
        for _ in range(400):
            ap = a_ok.copy()
            for l in np.unique(layer_idx):
                m = layer_idx == l
                ap[m] = rng.permutation(ap[m])
            null.append(stats.spearmanr(ap, g_ok).statistic)
        null = np.array(null)
        p = float((np.abs(null) >= abs(rho)).mean())
        rows.append(dict(model=NAME.get(tag, tag), k=kk, rho=float(rho), p=p, n=int(ok.sum())))
print("\n%(model)-14s %(k)2s %(rho)8s %(p)8s %(n)7s" % dict(model="model", k="k", rho="rho", p="p", n="n"))
for r in rows:
    print("%(model)-14s %(k)2d %(rho)8.3f %(p)8.3f %(n)7d" % r)

fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.9))
ax = axes[0]
names = sorted(set(r["model"] for r in rows))
x = np.arange(len(names))
for j, kk in enumerate([1, 3, 10]):
    vals = [next((r["rho"] for r in rows if r["model"] == n and r["k"] == kk), np.nan) for n in names]
    ax.bar(x + (j - 1) * 0.26, vals, width=0.24, label=f"$k$={kk}")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.2)
ax.set_ylabel(r"Spearman $\rho$ (alignment vs next-layer growth)")
ax.set_title("(a) Does alignment predict growth?", loc="left")
ax.legend(fontsize=7.2); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
for tag, d in D.items():
    s = np.median(d["sig"], axis=0)                    # (layer, k)
    if s.shape[1] < 3:
        continue
    lay = np.arange(s.shape[0])
    ax.plot(lay / max(lay[-1], 1), s[:, 1] / s[:, 0], "-", lw=1.1,
            color=COL.get(NAME.get(tag, tag), "gray"), label=NAME.get(tag, tag))
ax.axhline(1.0, color="k", ls=":", lw=0.8)
ax.set_xlabel("normalized depth")
ax.set_ylabel(r"$\sigma_2/\sigma_1$ of the block Jacobian")
ax.set_title("(b) Is there a single expanding direction? (1 = degenerate)", loc="left")
ax.legend(fontsize=5.6, ncol=2); ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "pack_align_growth.png")

json.dump(dict(levels=stats_rows, growth=rows),
          open(os.path.join(HERE, "analysis_update", "pack_align.json"), "w"), indent=1)
