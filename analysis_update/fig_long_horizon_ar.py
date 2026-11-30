"""Generate long-horizon panel-(a) figures in the requested 4-panel order:
  (a) Independent autoregressive (T=0)
  (b) Teacher-forced (T=0, W=4096)
  (c) Soft replay (T=1)
  (d) Closed soft loop (T=1)

Overwrites:
  - long_horizon_ind_grid.png (T=0 independent autoregressive grid across 12 models)
  - long_horizon_ar_<tag>.png (2x2 per model in the order above)
"""
import os
import sys
import glob
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import HERE
from looputil import TAGS, LEGACY, meta_layers_of
from style import plt, save

MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]
LAYER_COLS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# Legacy T1e-9 / greedy folder mapping
T1E9_CANDS = {
    "DeepSeek-1.5B": ["results/softloop/ds15v2/T1e-9/softloop.npz", "results/softloop/ds15/T1e-9/softloop.npz"],
    "Qwen2.5-3B":    ["results/softloop/qwen25_3b/T1e-9/softloop.npz"],
    "Qwen3-4B":      ["results/softloop/qwen3_4b/T1e-9/softloop.npz"],
    "Qwen3.5-2B":    ["results/softloop/qwen3_5/T1e-9/softloop.npz", "results/softloop_greedy/qwen3_5/softloop.npz"],
    "Phi-4-mini":    ["results/softloop/phi4mini/T1e-9/softloop.npz"],
    "DeepSeek-14B":  ["results_big/softloop/ds14/T1e-9/softloop.npz"],
    "Qwen3-14B":     [],
    "Qwen3.5-9B":    ["results/softloop/qwen35_9b/T1e-9/softloop.npz", "results_big/softloop/qwen35_9b/T1e-9/softloop.npz"],
    "Phi-4":         [],
    "Mamba-130m":    ["results/softloop/mamba130/T1e-9/softloop.npz"],
    "Pythia-410m":   ["results/softloop/pythia410/T1e-9/softloop.npz", "results/softloop_greedy/pythia410/softloop.npz"],
    "randQwen":      ["results/softloop/randqwen/T1e-9/softloop.npz", "results/softloop_greedy/randqwen/softloop.npz"],
}


def _pick_4_layers(dh, all_lay):
    """Drop layer 0 if present and pick up to 4 evenly spaced layers."""
    picks = [i for i, l in enumerate(all_lay) if l > 0]
    if not picks:
        picks = list(range(len(all_lay)))
    if len(picks) > 4:
        idx = np.linspace(0, len(picks) - 1, 4, dtype=int)
        picks = [picks[i] for i in idx]
    return dh[:, picks, :], [all_lay[i] for i in picks]


def load_ind_t0(name):
    """Load independent autoregressive T=0 data (prefer 128-dir argmax, fallback to T1e-9 / greedy)."""
    tag = TAGS[name]
    chunks = sorted(glob.glob(os.path.join(HERE, "results", "longloop_argmax", tag, "T0", "k*", "softloop.npz")))
    if chunks:
        dhs = [np.load(cp, allow_pickle=True)["dh"].astype(float) for cp in chunks]
        dh = np.concatenate(dhs, axis=0)
        layers = meta_layers_of(chunks[0])
        mpath = os.path.join(os.path.dirname(chunks[0]), "meta.json")
        r = float(json.load(open(mpath)).get("r", np.nan)) if os.path.exists(mpath) else np.nan
        if layers is None or len(layers) != dh.shape[1]:
            layers = list(range(dh.shape[1]))
        return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1])

    for rel in T1E9_CANDS.get(name, []):
        p = os.path.join(HERE, rel)
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        dh = z["dh"].astype(float)
        layers = meta_layers_of(p)
        mpath = os.path.join(os.path.dirname(p), "meta.json")
        r = float(json.load(open(mpath)).get("r", np.nan)) if os.path.exists(mpath) else np.nan
        if layers is None or len(layers) != dh.shape[1]:
            layers = list(range(dh.shape[1]))
        dh, layers = _pick_4_layers(dh, layers)
        return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1])
    return None


def load_tf_t0(name):
    """Load teacher-forced T=0 (W=4096) data, preferring >=128-dir runs."""
    tag = TAGS[name]
    for cand in [
        os.path.join(HERE, "results", "longtf_128", tag, "a1.npz"),
        os.path.join(HERE, "results", "window_law", f"{tag}_w4096", "a1.npz"),
        os.path.join(HERE, "results", "longtf", tag, "a1.npz"),
    ]:
        if os.path.exists(cand):
            z = np.load(cand, allow_pickle=True)
            dh = z["dh_norm"][0].astype(float)
            all_lay = z["layers"].astype(int).tolist()
            dh, layers = _pick_4_layers(dh, all_lay)
            return dict(dh=dh, layers=layers, r=float(z["radii"][0]), T=dh.shape[-1])
    if name == "Qwen3.5-2B":
        p2 = os.path.join(HERE, "results", "long_a1", "qwen3_5_w4096", "a1.npz")
        if os.path.exists(p2):
            z = np.load(p2, allow_pickle=True)
            dh, layers = _pick_4_layers(z["dh_norm"][0].astype(float), z["layers"].astype(int).tolist())
            return dict(dh=dh, layers=layers, r=float(z["radii"][0]), T=dh.shape[-1])
    return None


def load_loop_mode(name, mode="loop", T="T1.0"):
    """Load T=1 loop/replay data, preferring >=128-dir chunked runs (v4/v3/v3b), else longloop."""
    tag = TAGS[name]
    chunk_globs = [
        os.path.join(HERE, "results", "longloop_v4", tag, "p1", "k*", mode, "softloop.npz"),
        os.path.join(HERE, "results", "longloop_v3", tag, T, "k*", mode, "softloop.npz"),
        os.path.join(HERE, "results", "longloop_v3b", tag, T, "k*", mode, "softloop.npz"),
    ]
    for pat in chunk_globs:
        chunks = sorted(glob.glob(pat))
        if chunks:
            dhs = [np.load(cp, allow_pickle=True)["dh"].astype(float) for cp in chunks]
            dh = np.concatenate(dhs, axis=0)
            layers = meta_layers_of(chunks[0])
            mpath = os.path.join(os.path.dirname(chunks[0]), "meta.json")
            if not os.path.exists(mpath):
                mpath = os.path.join(os.path.dirname(os.path.dirname(chunks[0])), "meta.json")
            r = float(json.load(open(mpath)).get("r", np.nan)) if os.path.exists(mpath) else np.nan
            if layers is None or len(layers) != dh.shape[1]:
                layers = list(range(dh.shape[1]))
            return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1])

    p = os.path.join(HERE, "results", "longloop", tag, T, mode, "softloop.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        dh = z["dh"].astype(float)
        layers = meta_layers_of(p)
        mpath = os.path.join(HERE, "results", "longloop", tag, T, mode, "meta.json")
        if not os.path.exists(mpath):
            mpath = os.path.join(HERE, "results", "longloop", tag, T, "meta.json")
        r = float(json.load(open(mpath)).get("r", np.nan)) if os.path.exists(mpath) else np.nan
        if layers is None or len(layers) != dh.shape[1]:
            layers = list(range(dh.shape[1]))
        return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1])
    return None


def plot_panel_a(ax, data, title, show_ylabel=True, show_xlabel=True):
    dh = np.maximum(data["dh"], 1e-12)
    t = np.arange(1, dh.shape[-1])
    layers = data["layers"]
    nlay = dh.shape[1]
    cols = LAYER_COLS if nlay <= 4 else plt.cm.viridis(np.linspace(0.05, 0.95, nlay))
    for li in range(nlay):
        a = np.median(dh[:, li, :], axis=0)
        ax.loglog(t, a[1:], lw=1.1, color=cols[li], label=f"layer {layers[li]}")
    ax.set_title(title, fontsize=8.6)
    if show_xlabel:
        ax.set_xlabel(r"generated token $t$ (log)", fontsize=7.8)
    if show_ylabel:
        ax.set_ylabel(r"$a(t,\ell)=\|\delta h_{t,\ell}\|$", fontsize=7.8)
    ax.legend(fontsize=6.4, loc="best")
    ax.grid(alpha=0.25, which="both")


def mark_missing(ax, label):
    ax.text(0.5, 0.5, label, ha="center", va="center", transform=ax.transAxes,
            fontsize=8.8, color="#666666")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)


# 1. Overview grid for T=0 independent autoregressive generation
fig, axes = plt.subplots(3, 4, figsize=(16.4, 10.6))
for i, (ax, name) in enumerate(zip(axes.flat, MODELS)):
    dat = load_ind_t0(name)
    if dat is None:
        mark_missing(ax, f"{name}\n(no T=0 independent AR data yet)")
        continue
    r_str = f", $r={dat['r']:g}$" if np.isfinite(dat["r"]) else ""
    plot_panel_a(ax, dat, f"{name} ({dat['T']} tok, {dat['dh'].shape[0]} dirs{r_str})",
                 show_ylabel=(i % 4 == 0), show_xlabel=(i >= 8))
fig.suptitle(r"Long-horizon response $a(t,\ell)=\|\delta h_{t,\ell}\|$ (independent autoregressive, $T=0$, $W=4096$), all models",
             fontsize=11.4)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "long_horizon_ind_grid.png")

# 2. Per-model 2x2 figures in exact requested order:
#    (a) Independent AR (T=0)
#    (b) Teacher-forced (T=0)
#    (c) Soft replay (T=1)
#    (d) Closed soft loop (T=1)
for name in MODELS:
    dind = load_ind_t0(name)
    dtf = load_tf_t0(name)
    drp = load_loop_mode(name, "replay", "T1.0")
    dlp = load_loop_mode(name, "loop", "T1.0")
    slots = [
        (dind, "(a) Independent autoregressive ($T=0$)"),
        (dtf,  "(b) Teacher-forced ($T=0$, $W=4096$)"),
        (drp,  "(c) Soft replay ($T=1$)"),
        (dlp,  "(d) Closed soft loop ($T=1$)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    for idx, (ax, (dat, mode_lbl)) in enumerate(zip(axes.flat, slots)):
        if dat is None:
            mark_missing(ax, f"{mode_lbl}\n(generating / no data yet)")
            continue
        r_str = f", $r={dat['r']:g}$" if np.isfinite(dat["r"]) else ""
        plot_panel_a(ax, dat, f"{mode_lbl} ({dat['T']} tok, {dat['dh'].shape[0]} dirs{r_str})",
                     show_ylabel=(idx % 2 == 0), show_xlabel=(idx >= 2))
    fig.suptitle(f"{name}: long-horizon response across layers and generation modes", fontsize=11.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, f"long_horizon_ar_{TAGS[name]}.png")

print("all long_horizon_ar (T=0 ind, T=0 TF, T=1 replay, T=1 soft loop) figures generated")
