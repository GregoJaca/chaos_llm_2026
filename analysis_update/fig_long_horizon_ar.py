"""Long-horizon figures for the mode comparison.

  (a) independent autoregressive (argmax feedback, T=0-equivalent)
  (b) teacher-forced (no feedback)
  (c) replay of the AR reference trajectory (feedback removed)
  (d) closed soft loop (T=1)

Outputs
  long_horizon_ind_grid.png      12 models x response a(t,l), AR
  long_horizon_ar_<tag>.png      2x2 per model, the four modes
  long_horizon_divergence_ecdf.png   token-divergence ECDF, AR vs closed loop
  long_horizon_mode_summary.png      fraction diverged, model x mode

Divergence is measured from the recorded token streams as
    first t with top1_rows[k, t] != top1_rows[0, t]
using row 0 (the unperturbed in-batch reference) as the comparison, never the
HF `generate` baseline, and never torch.topk (which disagrees with argmax on
fp16 logit ties -- that bug produced spurious "divergence at t=1").
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from horizon import load_ar, load_loop, load_tf, div_stats, summary
from looputil import TAGS
from style import plt, save

MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]
LAYER_COLS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
MODE_COLS = {"ar": "#1f77b4", "loop": "#d62728", "replay": "#7f7f7f"}


def pick4(dh, layers):
    idx = [i for i, l in enumerate(layers) if l > 0] or list(range(len(layers)))
    if len(idx) > 4:
        idx = [idx[i] for i in np.linspace(0, len(idx) - 1, 4, dtype=int)]
    return dh[:, idx, :], [layers[i] for i in idx]


def plot_response(ax, d, title, show_ylabel=True, show_xlabel=True, mark_div=True):
    dh = np.maximum(d["dh"], 1e-12)
    layers = d["layers"]
    nlay = dh.shape[1]
    cols = LAYER_COLS if nlay <= 4 else plt.cm.viridis(np.linspace(0.05, 0.95, nlay))
    t = np.arange(1, dh.shape[-1])
    for li in range(nlay):
        a = np.median(dh[:, li, :], axis=0)
        ax.loglog(t, a[1:], lw=1.1, color=cols[li], label=f"layer {layers[li]}")
    info = ""
    tr = d.get("top1_rows")
    if tr is not None:
        st = div_stats(tr)
        fd = st["onset"]
        ok = fd >= 0
        info = f"{ok.mean()*100:.0f}% diverge"
        if ok.any():
            med = np.median(fd[ok])
            info += f", median t={med:.0f}"
            if mark_div:
                ax.axvline(max(med, 1), color="#555555", ls=":", lw=1.0)
    elif d.get("mode") == "tf":
        info = "no feedback by construction"
    ax.set_title(title + (f"\n{info}" if info else ""), fontsize=8.2)
    if show_xlabel:
        ax.set_xlabel(r"generated token $t$ (log)", fontsize=7.6)
    if show_ylabel:
        ax.set_ylabel(r"$a(t,\ell)=\|\delta h_{t,\ell}\|$", fontsize=7.6)
    ax.legend(fontsize=6.0, loc="best")
    ax.grid(alpha=0.25, which="both")


def missing(ax, label):
    ax.text(0.5, 0.5, label, ha="center", va="center", transform=ax.transAxes,
            fontsize=8.6, color="#666666")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)


def load_all(name):
    tag = TAGS[name]
    ar = load_ar(tag)
    lpb = load_loop(tag, "loop")
    rpl = load_loop(tag, "replay")
    tf = load_tf(tag)
    for d, mode in ((ar, "ar"), (lpb, "loop"), (rpl, "replay"), (tf, "tf")):
        if d is not None:
            d["mode"] = mode
            if d["dh"].shape[1] > 4:
                d["dh"], d["layers"] = pick4(d["dh"], d["layers"])
    return ar, tf, rpl, lpb


DATA = {name: load_all(name) for name in MODELS}

# ---------------------------------------------------------------- grid (AR)
fig, axes = plt.subplots(3, 4, figsize=(16.4, 10.6))
for i, (ax, name) in enumerate(zip(axes.flat, MODELS)):
    d = DATA[name][0]
    if d is None:
        missing(ax, f"{name}\n(no AR data)")
        continue
    r = f", $r={d['r']:g}$" if np.isfinite(d["r"]) else ""
    plot_response(ax, d, f"{name} ({d['T']} tok, {d['dirs']} dirs{r})",
                  show_ylabel=(i % 4 == 0), show_xlabel=(i >= 8))
fig.suptitle(r"Independent autoregressive long-horizon response "
             r"$a(t,\ell)=\|\delta h_{t,\ell}\|$ (argmax feedback, dense $r$), all models",
             fontsize=11.4)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "long_horizon_ind_grid.png")

# ---------------------------------------------------------------- 2x2 per model
SLOTS = [("(a) independent AR ($T\\to0$)"),
         ("(b) teacher forced (no feedback)"),
         ("(c) replay of AR trajectory"),
         ("(d) closed soft loop ($T=1$)")]
for name in MODELS:
    ds = DATA[name]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    for idx, (ax, (d, lbl)) in enumerate(zip(axes.flat, zip(ds, SLOTS))):
        if d is None:
            missing(ax, f"{lbl}\n(no data)")
            continue
        r = f", $r={d['r']:g}$" if np.isfinite(d["r"]) else ""
        plot_response(ax, d, f"{lbl} ({d['T']} tok, {d['dirs']} dirs{r})",
                      show_ylabel=(idx % 2 == 0), show_xlabel=(idx >= 2))
    fig.suptitle(f"{name}: long-horizon response across layers and generation modes",
                 fontsize=11.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, f"long_horizon_ar_{TAGS[name]}.png")

# ---------------------------------------------------------------- ECDF
fig, axes = plt.subplots(3, 4, figsize=(15.6, 9.6), sharex=True)
for i, (ax, name) in enumerate(zip(axes.flat, MODELS)):
    ar, tf, rpl, lpb = DATA[name]
    any_curve = False
    for d, key, lbl in ((ar, "ar", "independent AR"), (lpb, "loop", "closed loop"),
                        (rpl, "replay", "replay")):
        if d is None or d.get("top1_rows") is None:
            continue
        fd = div_stats(d["top1_rows"])["onset"]
        T = d["T"]
        xs = np.sort(np.where(fd >= 0, fd, T))
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.step(xs, ys, where="post", color=MODE_COLS[key], lw=1.3,
                label=f"{lbl} ({np.sum(fd>=0)}/{len(fd)})")
        any_curve = True
    if not any_curve:
        missing(ax, f"{name}\n(no token data)")
        continue
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-0.5, max(d["T"] for d in DATA[name] if d is not None) * 1.02)
    ax.set_ylim(0, 1.02)
    ax.axhline(1.0, color="#bbbbbb", lw=0.8)
    ax.set_title(name, fontsize=8.8)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=5.8, loc="lower right")
    if i % 4 == 0:
        ax.set_ylabel("fraction diverged", fontsize=7.8)
    if i >= 8:
        ax.set_xlabel(r"first token-divergence time (symlog)", fontsize=7.7)
fig.suptitle("Persistent token divergence, independent AR vs closed soft loop\n"
             "(ECDF over directions; never-diverged directions censored at $T$, "
             "so curve height at the right edge is the diverged fraction)", fontsize=10.2)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "long_horizon_divergence_ecdf.png")

# ---------------------------------------------------------------- summary
rows, frac = [], np.full((len(MODELS), 3), np.nan)
for i, name in enumerate(MODELS):
    cells = []
    for j, (d, key) in enumerate(zip(DATA[name][:1] + DATA[name][2:], ("ar", "replay", "loop"))):
        s = summary(d)
        if s and "frac" in s:
            frac[i, j] = s["frac"]
            cells.append(f"{s['frac']*100:.0f}%")
        else:
            cells.append("--")
    r = DATA[name][0]["r"] if DATA[name][0] else np.nan
    rows.append([f"{name} (r={r:g})" if np.isfinite(r) else name] + cells)

fig, ax = plt.subplots(figsize=(6.6, 6.2))
im = ax.imshow(frac, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(3), ["independent AR", "replay (control)", "closed loop"], fontsize=8)
ax.set_yticks(range(len(MODELS)), [r[0] for r in rows], fontsize=7.6)
for i in range(len(MODELS)):
    for j in range(3):
        if np.isfinite(frac[i, j]):
            ax.text(j, i, f"{frac[i,j]*100:.0f}", ha="center", va="center",
                    fontsize=7.5, color="black")
        else:
            ax.text(j, i, "--", ha="center", va="center", fontsize=7.5, color="#888888")
ax.set_title("Fraction of directions with persistent divergence\n(50-token majority window; 0 = feedback control)", fontsize=9.5)
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
fig.tight_layout()
save(fig, "long_horizon_mode_summary.png")

for name in MODELS:
    print(name, [summary(d) for d in DATA[name][:1] + DATA[name][2:]])
print("long_horizon_ar figures written")
