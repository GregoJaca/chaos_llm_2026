"""Remake long_horizon.png keeping only panel (a) across all models, controls, and loop modes."""
import os
import sys
import glob
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import COL, HERE
from looputil import TAGS, meta_layers_of
from style import plt, save

MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]

LAYER_COLS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def load_tf(name):
    """Load latest long teacher-forced data for model `name`."""
    tag = TAGS[name]
    p = os.path.join(HERE, "results", "longtf", tag, "a1.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        dh = z["dh_norm"][0].astype(float)  # (dirs, layers, T)
        layers = z["layers"].astype(int).tolist()
        r = float(z["radii"][0])
        return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1], label="TF, W=4096")
    # Fallback for Qwen3.5-2B: long_a1 w4096 (8 layers -> pick 4 evenly spaced)
    if name == "Qwen3.5-2B":
        p2 = os.path.join(HERE, "results", "long_a1", "qwen3_5_w4096", "a1.npz")
        if os.path.exists(p2):
            z = np.load(p2, allow_pickle=True)
            all_lay = z["layers"].astype(int).tolist()
            # skip layer 0 (identical to embedding in TF) and pick 4 layers across stack
            picks = [i for i, l in enumerate(all_lay) if l > 0]
            if len(picks) > 4:
                idx = np.linspace(0, len(picks) - 1, 4, dtype=int)
                picks = [picks[i] for i in idx]
            dh = z["dh_norm"][0][:, picks, :].astype(float)
            layers = [all_lay[i] for i in picks]
            r = float(z["radii"][0])
            return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1], label="TF, W=4096")
    return None


def load_loop_mode(name, mode="loop", T="T1.0"):
    """Load latest long-horizon loop or replay data (all saved layers)."""
    tag = TAGS[name]
    # Prefer longloop (3000/1600 steps), else pool chunks in longloop_v3b (800 steps)
    p = os.path.join(HERE, "results", "longloop", tag, T, mode, "softloop.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        dh = z["dh"].astype(float)  # (dirs, layers, steps)
        layers = meta_layers_of(p)
        mpath = os.path.join(HERE, "results", "longloop", tag, T, "meta.json")
        if not os.path.exists(mpath):
            mpath = os.path.join(HERE, "results", "longloop", tag, T, mode, "meta.json")
        r = float(json.load(open(mpath)).get("r", np.nan)) if os.path.exists(mpath) else np.nan
        if layers is None or len(layers) != dh.shape[1]:
            layers = list(range(dh.shape[1]))
        return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1], label=f"{mode}, {T}")

    # Pool chunks from longloop_v3b
    chunks = sorted(glob.glob(os.path.join(HERE, "results", "longloop_v3b", tag, T, "k*", mode, "softloop.npz")))
    if chunks:
        dhs = []
        layers = meta_layers_of(chunks[0])
        mpath = os.path.join(os.path.dirname(os.path.dirname(chunks[0])), "meta.json")
        r = float(json.load(open(mpath)).get("r", np.nan)) if os.path.exists(mpath) else np.nan
        for cp in chunks:
            dhs.append(np.load(cp, allow_pickle=True)["dh"].astype(float))
        dh = np.concatenate(dhs, axis=0)
        if layers is None or len(layers) != dh.shape[1]:
            layers = list(range(dh.shape[1]))
        return dict(dh=dh, layers=layers, r=r, T=dh.shape[-1], label=f"{mode}, {T}")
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
    ax.set_title(title, fontsize=8.8)
    if show_xlabel:
        ax.set_xlabel(r"generated token $t$ (log)", fontsize=7.8)
    if show_ylabel:
        ax.set_ylabel(r"$a(t,\ell)=\|\delta h_{t,\ell}\|$", fontsize=7.8)
    ax.legend(fontsize=6.4, loc="best")
    ax.grid(alpha=0.25, which="both")


# 1. Remake of original 4000-token DeepSeek-1.5B figure keeping ONLY panel (a)
p4k = os.path.join(HERE, "results", "local_data", "a1_4k_test.npz")
if os.path.exists(p4k):
    d4k = np.load(p4k, allow_pickle=True)
    A = np.maximum(d4k["dh_norm"][0].astype(float), 1e-12)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    t = np.arange(1, A.shape[-1])
    for li, c in zip(range(A.shape[1]), LAYER_COLS):
        a = np.median(A[:, li, :], axis=0)
        ax.loglog(t, a[1:], lw=1.1, color=c, label=f"layer {int(d4k['layers'][li])}")
    ax.set_xlabel(r"generated token $t$ (log)")
    ax.set_ylabel(r"$a(t,\ell)=\|\delta h_{t,\ell}\|$")
    ax.set_title("DeepSeek-1.5B: response over 4000 tokens (teacher-forced, $W=100$, $r=0.1$)", loc="left")
    ax.legend(fontsize=8.0)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    save(fig, "long_horizon_4k_deepseek.png")


# 2. Overview grids (3x4, all 12 models): TF, Closed soft loop T=1, Replay T=1
for key, loader, fname, suptitle in [
    ("tf", lambda n: load_tf(n), "long_horizon_tf_grid.png",
     r"Long-horizon response $a(t,\ell)=\|\delta h_{t,\ell}\|$ (teacher-forced, $W=4096$), all models"),
    ("loop", lambda n: load_loop_mode(n, "loop", "T1.0"), "long_horizon_loop_grid.png",
     r"Long-horizon response $a(t,\ell)=\|\delta h_{t,\ell}\|$ (closed soft loop, $T=1$, $W=4096$), all models"),
    ("replay", lambda n: load_loop_mode(n, "replay", "T1.0"), "long_horizon_replay_grid.png",
     r"Long-horizon response $a(t,\ell)=\|\delta h_{t,\ell}\|$ (network-only soft replay, $T=1$, $W=4096$), all models"),
]:
    fig, axes = plt.subplots(3, 4, figsize=(16.4, 10.6))
    for i, (ax, name) in enumerate(zip(axes.flat, MODELS)):
        dat = loader(name)
        if dat is None:
            ax.axis("off")
            continue
        r_str = f", $r={dat['r']:g}$" if np.isfinite(dat["r"]) else ""
        plot_panel_a(ax, dat, f"{name} ({dat['T']} tok, {dat['dh'].shape[0]} dirs{r_str})",
                     show_ylabel=(i % 4 == 0), show_xlabel=(i >= 8))
    fig.suptitle(suptitle, fontsize=11.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, fname)


# 3. Per-model 3-panel figures: (a) Teacher-forced, (b) Closed soft loop (T=1), (c) Replay (T=1)
for name in MODELS:
    dtf = load_tf(name)
    dlp = load_loop_mode(name, "loop", "T1.0")
    drp = load_loop_mode(name, "replay", "T1.0")
    panels = [(p, lbl) for p, lbl in [
        (dtf, "Teacher-forced ($W=4096$)"),
        (dlp, "Closed soft loop ($T=1$)"),
        (drp, "Soft replay ($T=1$)"),
    ] if p is not None]
    if not panels:
        continue
    fig, axes = plt.subplots(1, len(panels), figsize=(5.3 * len(panels), 4.3))
    if len(panels) == 1:
        axes = [axes]
    for j, (ax, (dat, mode_lbl)) in enumerate(zip(axes, panels)):
        r_str = f", $r={dat['r']:g}$" if np.isfinite(dat["r"]) else ""
        plot_panel_a(ax, dat, f"({chr(97+j)}) {mode_lbl} ({dat['T']} tok, {dat['dh'].shape[0]} dirs{r_str})",
                     show_ylabel=(j == 0), show_xlabel=True)
    fig.suptitle(f"{name}: long-horizon response across layers", fontsize=11.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, f"long_horizon_{TAGS[name]}.png")


# 4. Closed soft loop across temperatures T=0.5, 1.0, 2.0 (last saved layer, all models with loop data)
fig, axes = plt.subplots(3, 4, figsize=(16.4, 10.6))
T_COLS = {"T0.5": "#1f77b4", "T1.0": "#d62728", "T2.0": "#2ca02c"}
for i, (ax, name) in enumerate(zip(axes.flat, MODELS)):
    drew = False
    for Ttag, c in T_COLS.items():
        dat = load_loop_mode(name, "loop", Ttag)
        if dat is None:
            continue
        dh = np.maximum(dat["dh"][:, -1, :], 1e-12)
        a = np.median(dh, axis=0)
        t = np.arange(1, len(a))
        ax.loglog(t, a[1:], lw=1.2, color=c, label=f"{Ttag} ({dat['T']} tok)")
        drew = True
    if not drew:
        ax.axis("off")
        continue
    ax.set_title(name, fontsize=8.8)
    if i >= 8:
        ax.set_xlabel(r"generated token $t$ (log)", fontsize=7.8)
    if i % 4 == 0:
        ax.set_ylabel(r"$a(t,L)=\|\delta h_{t,L}\|$", fontsize=7.8)
    ax.legend(fontsize=6.6)
    ax.grid(alpha=0.25, which="both")
fig.suptitle(r"Closed soft loop response $\|\delta h_{t,L}\|$ at last saved layer across temperatures ($T=0.5, 1.0, 2.0$)", fontsize=11.4)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "long_horizon_loop_temps_grid.png")
print("all long_horizon figures generated")
