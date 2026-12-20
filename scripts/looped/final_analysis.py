"""Final figure suite for the expanded looped-LM campaign.

Generates figure-first summaries for fine/ultrafine radius calibration,
temperature, prompt/seed variability, radius x R maps, matched Inkling
trained/Base runs, margin regulation, and finite-scale growth.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import expanded_analysis as ea  # noqa: E402

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32", "sensenova_fp32",
        "inkling_fp32", "inkling_base_fp32"]
PRETTY = ea.PRETTY
COLORS = ea.COLORS
HORIZONS = [50, 100, 200, 400, 800]


def med(vals):
    a = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    return float(np.median(a)) if a else float("nan")


def load_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def fine_rows(rows):
    return [r for r in rows if r["phase"] in ("fine", "ultrafine")]


def select_radius(rows, tag):
    rr = [r for r in rows if r["tag"] == tag and r["mode"] == "loop"
          and r["phase"] in ("fine", "ultrafine") and float(r["r"]) > 0]
    if not rr:
        return None
    clean = [r for r in rr if not int(r.get("floor_flag", 0) or 0)]
    unique = [r for r in clean if sum(1 for x in rr if x["response_sig"] == r["response_sig"]) == 1]
    return min(unique or clean or rr, key=lambda r: abs(float(r["win_T800"]) - .5))


def run_path(root, tag, r, mode):
    for sub in ("fine_r", "ultrafine_r"):
        p = root / tag / "p0" / sub / f"r{r:g}" / mode / "softloop.npz"
        if p.exists():
            return p
    return root / tag / "p0" / "fine_r" / f"r{r:g}" / mode / "softloop.npz"


def window_end(flips):
    fl = np.asarray(flips, bool)
    K, T = fl.shape
    if T < 50:
        return np.full(K, -1, int)
    c = np.concatenate([np.zeros((K, 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
    hit = (c[:, 50:] - c[:, :-50]) >= 25
    out = np.full(K, -1, int)
    for k in range(K):
        idx = np.flatnonzero(hit[k])
        if idx.size:
            out[k] = idx[0] + 49
    return out


def fine_figures(rows, root, figdir, plt):
    fine = fine_rows(rows)
    tags = [t for t in TAGS if any(r["tag"] == t for r in fine)]
    for mode in ("ar", "loop"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        for ax, tag in zip(axes.ravel(), tags):
            rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
            radii = sorted(set(float(r["r"]) for r in rr))
            for H, alpha in zip(HORIZONS, [.35, .5, .7, .85, 1.0]):
                vals = [med([r[f"win_T{H}"] for r in rr if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=3, lw=1.3, alpha=alpha, label=f"T={H}")
            ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("requested prompt-embedding radius r")
            ax.set_ylabel("window-diverged fraction")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, ncol=2, fontsize=7)
        for ax in axes.ravel()[len(tags):]:
            ax.axis("off")
        fig.suptitle(f"Fine and ultrafine calibration — {mode.upper()}", y=.995)
        ea.save(fig, figdir / f"final_fine_{mode}_horizon.png")

    for mode in ("ar", "loop"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        for ax, tag in zip(axes.ravel(), tags):
            rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
            radii = sorted(set(float(r["r"]) for r in rr))
            for key, label, color in [("med_first", "first flip", COLORS[mode]),
                                      ("med_window_end", "25-in-50 complete", "#9467bd")]:
                vals = [med([r[key] for r in rr if float(r["r"]) == x]) for x in radii]
                q1 = [med([r["first_q25"] if key == "med_first" else r["window_q25"] for r in rr if float(r["r"]) == x]) for x in radii]
                q3 = [med([r["first_q75"] if key == "med_first" else r["window_q75"] for r in rr if float(r["r"]) == x]) for x in radii]
                if not np.isfinite(vals).any():
                    ax.text(.5, .5, "no token flips", ha="center", transform=ax.transAxes)
                    continue
                ax.plot(radii, vals, marker="o", ms=3.5, lw=1.5, color=color, label=label)
                ax.fill_between(radii, q1, q3, color=color, alpha=.12)
            ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
            ax.set_xlabel("requested radius r"); ax.set_ylabel("steps from prompt")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
        for ax in axes.ravel()[len(tags):]:
            ax.axis("off")
        fig.suptitle(f"Latency to token divergence — {mode.upper()}", y=.995)
        ea.save(fig, figdir / f"final_fine_{mode}_latency.png")

    # Pass growth.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, tag in zip(axes.ravel(), tags):
        for mode in ("ar", "loop"):
            rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
            radii = sorted(set(float(r["r"]) for r in rr))
            for when, ls in (("t0", "-"), ("tend", "--")):
                vals = [med([r[f"pass_growth_{when}"] for r in rr if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, ls, marker="o", ms=3, lw=1.3, color=COLORS[mode], label=f"{mode.upper()} {when}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("requested radius r"); ax.set_ylabel("geometric-mean pass growth")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.5, ncol=2)
    for ax in axes.ravel()[len(tags):]:
        ax.axis("off")
    fig.suptitle("Within-token amplification across the fine radius grid", y=.995)
    ea.save(fig, figdir / "final_fine_pass_growth.png")

    # Initial response plateaus and effective radius.
    for quantity, ylabel, name in [("dh_0", "median dh(0)", "dh0_plateaus"),
                                    ("r_eff", "effective radius after cast", "effective_radius")]:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        for ax, tag in zip(axes.ravel(), tags):
            for mode in ("ar", "loop"):
                rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
                radii = sorted(set(float(r["r"]) for r in rr))
                vals = [med([r[quantity] for r in rr if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, color=COLORS[mode], label=mode.upper())
            ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-12)
            ax.set_xlabel("requested radius r"); ax.set_ylabel(ylabel)
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
        for ax in axes.ravel()[len(tags):]:
            ax.axis("off")
        fig.suptitle("Initial response and precision plateaus" if quantity == "dh_0" else "Requested versus effective perturbation radius", y=.995)
        ea.save(fig, figdir / f"final_fine_{name}.png")

    # Hidden growth versus token divergence.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, tag in zip(axes.ravel(), tags):
        rr = [r for r in fine if r["tag"] == tag and float(r["r"]) > 0]
        for mode in ("ar", "loop"):
            ss = [r for r in rr if r["mode"] == mode]
            ax.scatter([float(r["win_T800"]) for r in ss], [float(r["amp"]) for r in ss],
                       s=26, alpha=.8, color=COLORS[mode], label=mode.upper())
        ax.set_xscale("linear"); ax.set_yscale("log"); ax.set_xlim(-.03, 1.03)
        ax.set_xlabel("window-diverged fraction at T=800")
        ax.set_ylabel("dh(T-1) / dh(0)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7)
    for ax in axes.ravel()[len(tags):]:
        ax.axis("off")
    fig.suptitle("Hidden-state growth is not the same measurement as sustained token divergence", y=.995)
    ea.save(fig, figdir / "final_fine_hidden_vs_token.png")

    # Growth timescales.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, tag in zip(axes.ravel(), tags):
        for mode in ("ar", "loop"):
            rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
            radii = sorted(set(float(r["r"]) for r in rr))
            for factor, alpha in ((2, .45), (10, .7), (100, 1.0)):
                vals = [med([r[f"t_dh{factor}"] for r in rr if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=2.8, lw=1.2, alpha=alpha,
                        color=COLORS[mode], label=f"{mode.upper()} x{factor}")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("requested radius r"); ax.set_ylabel("step reaching dh(t)/dh(0)")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.2, ncol=2)
    for ax in axes.ravel()[len(tags):]:
        ax.axis("off")
    fig.suptitle("Hidden-state growth timescales across the fine radius grid", y=.995)
    ea.save(fig, figdir / "final_fine_growth_timescales.png")

    # ECDFs and selected hidden-state curves.
    for kind in ("first", "window"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        for ax, tag in zip(axes.ravel(), tags):
            sel = select_radius(rows, tag)
            if sel is None:
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            rsel = float(sel["r"])
            for mode in ("ar", "loop"):
                p = run_path(root, tag, rsel, mode)
                if not p.exists():
                    continue
                z = np.load(p, allow_pickle=True)
                fl = z["flips"].astype(bool)
                if kind == "first":
                    v = np.where(fl.any(axis=1), fl.argmax(axis=1), fl.shape[1] + 1)
                else:
                    v = window_end(fl); v = np.where(v >= 0, v, fl.shape[1] + 1)
                v = np.sort(v)
                if v.size:
                    ax.step(np.r_[0, v], np.arange(len(v) + 1) / len(v), where="post",
                            color=COLORS[mode], lw=1.7, label=mode.upper())
            ax.set_xscale("symlog", linthresh=10); ax.set_ylim(0, 1.03)
            ax.set_xlabel("first flip step" if kind == "first" else "step completing a 25-in-50 window")
            ax.set_ylabel("fraction of perturbation rows")
            ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
        for ax in axes.ravel()[len(tags):]:
            ax.axis("off")
        fig.suptitle("Time to first token flip" if kind == "first" else "Time to sustained token divergence", y=.995)
        ea.save(fig, figdir / f"final_fine_{kind}_ecdf.png")

    for normalized in (False, True):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        for ax, tag in zip(axes.ravel(), tags):
            sel = select_radius(rows, tag)
            if sel is None:
                ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
            rsel = float(sel["r"])
            for mode in ("ar", "loop"):
                p = run_path(root, tag, rsel, mode)
                if not p.exists():
                    continue
                z = np.load(p, allow_pickle=True)
                dh = np.median(z["dh_read"].astype(float), axis=0)
                if normalized:
                    dh = dh / max(dh[0], 1e-12)
                ax.plot(np.arange(1, len(dh) + 1), dh, color=COLORS[mode], lw=1.6, label=mode.upper())
            ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
            ax.set_xlabel("generated-token step")
            ax.set_ylabel("dh(t)/dh(0)" if normalized else "median readout distance dh(t)")
            ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
        for ax in axes.ravel()[len(tags):]:
            ax.axis("off")
        fig.suptitle("Selected regimes — normalized response" if normalized else "Selected regimes — absolute response", y=.995)
        ea.save(fig, figdir / ("final_fine_selected_dh_normalized.png" if normalized else "final_fine_selected_dh.png"))


def temp_figures(rows, figdir, plt):
    tags = ["ouro14_fp32", "ouro26_fp32"]
    for quantity, ylabel, name in [
        ("win_T400", "window-diverged fraction", "temp_win"),
        ("med_first", "median first flip", "temp_first"),
        ("med_window_end", "median 25-in-50 completion", "temp_window"),
        ("pass_growth_t0", "geometric-mean pass growth at t=0", "temp_pass"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, tag in zip(axes, tags):
            rr = [r for r in rows if r["tag"] == tag and r["phase"] == "temp"]
            temps = sorted(set(float(r["temp"]) for r in rr)); radii = sorted(set(float(r["r"]) for r in rr))
            for r in radii:
                vals = [med([x[quantity] for x in rr if float(x["temp"]) == t and float(x["r"]) == r]) for t in temps]
                ax.plot(temps, vals, marker="o", ms=4, lw=1.6, label=f"r={r:g}")
            ax.set_xscale("log"); ax.set_xlabel("feedback temperature theta")
            ax.set_ylabel(ylabel); ax.set_title(PRETTY[tag]); ax.legend(frameon=False, ncol=3, fontsize=7.5)
            if quantity == "win_T400":
                ax.set_ylim(-.03, 1.03)
            elif quantity in ("med_first", "med_window_end"):
                ax.set_yscale("symlog", linthresh=10)
        fig.suptitle(f"Ouro feedback-temperature sweep — {ylabel}", y=.995)
        ea.save(fig, figdir / f"final_{name}.png")

    # Horizon-resolved view at the most informative radius for each model.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tag, rsel in zip(axes, tags, (.01, .001)):
        rr = [r for r in rows if r["tag"] == tag and r["phase"] == "temp" and float(r["r"]) == rsel]
        temps = sorted(set(float(r["temp"]) for r in rr))
        for H, alpha, label in zip((50, 100, 200, 400, 800), (.35, .5, .7, .85, 1.0),
                                   ("T=50", "T=100", "T=200", "T=400", "full run")):
            vals = [med([x[f"win_T{H}"] for x in rr if float(x["temp"]) == t]) for t in temps]
            ax.plot(temps, vals, marker="o", ms=3.5, lw=1.4, alpha=alpha, label=label)
        ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("feedback temperature theta"); ax.set_ylabel("window-diverged fraction")
        ax.set_title(f"{PRETTY[tag]} — r={rsel:g}"); ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.suptitle("Horizon-resolved temperature transitions", y=.995)
    ea.save(fig, figdir / "final_temp_horizon.png")

    # Direct test of the earlier margin-regulation argument across temperature.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for j, tag in enumerate(tags):
        rr = [r for r in rows if r["tag"] == tag and r["phase"] == "temp"]
        temps = sorted(set(float(r["temp"]) for r in rr))
        for r in sorted(set(float(x["r"]) for x in rr)):
            sub = [x for x in rr if float(x["r"]) == r]
            low = [med([x["margin_low_frac"] for x in sub if float(x["temp"]) == t]) for t in temps]
            amp = [med([x["amp"] for x in sub if float(x["temp"]) == t]) for t in temps]
            axes[0, j].plot(temps, low, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
            axes[1, j].plot(temps, amp, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
        axes[0, j].set_ylim(-.03, 1.03)
        axes[1, j].set_yscale("log")
        axes[0, j].set_ylabel("fraction of steps with margin / theta < 1")
        axes[1, j].set_ylabel("hidden-state amplification dh(T-1)/dh(0)")
        for ax in axes[:, j]:
            ax.set_xscale("log"); ax.set_xlabel("feedback temperature theta")
            ax.legend(frameon=False, fontsize=7, ncol=3)
        axes[0, j].set_title(PRETTY[tag])
    fig.suptitle("Margin regulation is not sufficient at high feedback temperature", y=.995)
    ea.save(fig, figdir / "final_temp_margin_geometry.png")

    # Huginn provides a third architecture for the temperature control.
    hh = [r for r in rows if r["tag"] == "huginn_fp32" and r["phase"] == "temp"]
    if hh:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        temps = sorted(set(float(r["temp"]) for r in hh))
        for r in sorted(set(float(x["r"]) for x in hh)):
            sub = [x for x in hh if float(x["r"]) == r]
            for ax, quantity in zip(axes, ("win_T400", "med_first", "amp")):
                vals = [med([x[quantity] for x in sub if float(x["temp"]) == t]) for t in temps]
                ax.plot(temps, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
        axes[0].set_ylim(-.03, 1.03); axes[0].set_ylabel("window-diverged fraction")
        axes[1].set_yscale("symlog", linthresh=10); axes[1].set_ylabel("median first flip")
        axes[2].set_yscale("log"); axes[2].set_ylabel("hidden-state amplification")
        for ax in axes:
            ax.set_xscale("log"); ax.set_xlabel("feedback temperature theta")
            ax.legend(frameon=False, fontsize=7, ncol=3)
        axes[0].set_title("Huginn-0125 — token divergence")
        axes[1].set_title("Huginn-0125 — latency")
        axes[2].set_title("Huginn-0125 — hidden growth")
        fig.suptitle("Temperature control in a third looped architecture", y=.995)
        ea.save(fig, figdir / "final_huginn_temp.png")

    # Temperature x loop-count interaction (R=2 companion versus main R=4).
    rr = [r for r in rows if r["phase"] in ("temp", "temp_R2")]
    if any(r["phase"] == "temp_R2" for r in rr):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
        for i, tag in enumerate(tags):
            for j, R in enumerate((2, 4)):
                ax = axes[i, j]
                sub = [r for r in rr if r["tag"] == tag and int(r["R"]) == R]
                temps = sorted(set(float(r["temp"]) for r in sub)); radii = sorted(set(float(r["r"]) for r in sub))
                for r in radii:
                    vals = [med([x["win_T400"] for x in sub if float(x["temp"]) == t and float(x["r"]) == r]) for t in temps]
                    ax.plot(temps, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
                ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
                ax.set_xlabel("feedback temperature theta"); ax.set_ylabel("window-diverged fraction")
                ax.set_title(f"{PRETTY[tag]} — R={R}"); ax.legend(frameon=False, fontsize=7, ncol=3)
        fig.suptitle("Temperature response depends on loop count", y=.995)
        ea.save(fig, figdir / "final_temp_R_interaction.png")

    # Prompt replication of the R=2 temperature response.
    r2mp = [r for r in rows if r["phase"] == "temp_R2_mp"]
    if r2mp:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
        for i, tag in enumerate(("ouro14_fp32", "ouro26_fp32")):
            for ax, rsel in zip(axes[i], sorted(set(float(x["r"]) for x in r2mp if x["tag"] == tag))):
                for pi, color in ((0, "#1f77b4"), (1, "#d62728"), (2, "#2ca02c")):
                    if pi == 0:
                        sub = [x for x in rows if x["phase"] == "temp_R2" and x["tag"] == tag and float(x["r"]) == rsel]
                    else:
                        sub = [x for x in r2mp if x["tag"] == tag and int(x["prompt_idx"]) == pi and float(x["r"]) == rsel]
                    temps = sorted(set(float(x["temp"]) for x in sub))
                    vals = [med([x["win_T400"] for x in sub if float(x["temp"]) == t]) for t in temps]
                    ax.plot(temps, vals, marker="o", ms=3.5, lw=1.4, color=color, label=f"prompt {pi}")
                ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
                ax.set_xlabel("feedback temperature theta"); ax.set_ylabel("window-diverged fraction")
                ax.set_title(f"{PRETTY[tag]} R=2 — r={rsel:g}"); ax.legend(frameon=False, fontsize=7)
        fig.suptitle("Prompt dependence of the temperature response at R=2", y=.995)
        ea.save(fig, figdir / "final_temp_R2_prompts.png")

    # Prompt heatmaps, prompts 0..4, seed 7101 only.
    heat = [r for r in rows if r["phase"] in ("temp", "temp_mp", "temp_mp2") and int(r["seed"]) == 7101]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, (tag, r) in zip(axes.ravel(), [(t, x) for t in tags for x in sorted(set(float(y["r"]) for y in heat if y["tag"] == t))]):
        rr = [y for y in heat if y["tag"] == tag and float(y["r"]) == r]
        temps = sorted(set(float(y["temp"]) for y in rr))
        M = np.full((5, len(temps)), np.nan)
        for i, pi in enumerate(range(5)):
            for j, t in enumerate(temps):
                vals = [y["win_T400"] for y in rr if int(y["prompt_idx"]) == pi and float(y["temp"]) == t]
                if vals:
                    M[i, j] = med(vals)
        im = ax.imshow(M, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(temps))); ax.set_xticklabels([f"{t:g}" for t in temps], rotation=45)
        ax.set_yticks(range(5)); ax.set_yticklabels([f"p{i}" for i in range(5)])
        ax.set_xlabel("feedback temperature theta"); ax.set_title(f"{PRETTY[tag]} — r={r:g}")
        for i in range(5):
            for j in range(len(temps)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if M[i,j] < .55 else "black")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
    fig.suptitle("Prompt dependence of temperature-induced divergence (seed 7101)", y=.995)
    ea.save(fig, figdir / "final_temp_prompt_heatmap.png")

    # Seed replication scatter.
    seeds = [r for r in rows if r["phase"] == "temp_seed"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, tag in zip(axes, tags):
        for seed, color, marker in ((7102, "#1f77b4", "o"), (7103, "#d62728", "s")):
            xs, ys = [], []
            for r in seeds:
                if r["tag"] != tag or int(r["seed"]) != seed:
                    continue
                base = [x for x in heat if x["tag"] == tag and float(x["r"]) == float(r["r"])
                        and float(x["temp"]) == float(r["temp"]) and int(x["prompt_idx"]) == int(r["prompt_idx"])]
                if base:
                    xs.append(med([x["win_T400"] for x in base])); ys.append(float(r["win_T400"]))
            ax.scatter(xs, ys, s=42, alpha=.8, color=color, marker=marker, label=f"seed {seed}")
        ax.plot([0, 1], [0, 1], "k--", lw=.8, alpha=.5)
        ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("seed-7101 window-diverged fraction")
        ax.set_ylabel("replicated-seed window-diverged fraction")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False)
    fig.suptitle("Seed-to-seed variability at selected slow-regime cells", y=.995)
    ea.save(fig, figdir / "final_temp_seed_scatter.png")

    # Seeded random-initialization controls at the same selected cells.
    rand = [r for r in rows if r["phase"] == "rand_init"]
    if rand:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
        for ax, tag in zip(axes, tags):
            for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
                xs, ys = [], []
                for r in rand:
                    if r["tag"] != tag or r["mode"] != mode:
                        continue
                    base = []
                    for ph in ("temp", "temp_mp", "temp_mp2"):
                        base += [x for x in rows if x["phase"] == ph and x["tag"] == tag and x["mode"] == mode
                                 and int(x["seed"]) == 7101 and int(x["prompt_idx"]) == int(r["prompt_idx"])
                                 and np.isclose(float(x["temp"]), float(r["temp"]))
                                 and np.isclose(float(x["r"]), float(r["r"]))]
                    if base:
                        xs.append(med([x["win_T400"] for x in base])); ys.append(float(r["win_T400"]))
                ax.scatter(xs, ys, s=42, alpha=.8, color=color, label=mode.upper())
            ax.plot([0, 1], [0, 1], "k--", lw=.8, alpha=.5)
            ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("trained window-diverged fraction")
            ax.set_ylabel("random-init window-diverged fraction")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False)
        fig.suptitle("Seeded random-initialization controls at selected slow-regime cells", y=.995)
        ea.save(fig, figdir / "final_rand_init_compare.png")

    # Random-weight seed replication at the same selected cells (LOOP only).
    rseed = [r for r in rows if r["phase"] == "rand_init_seed" and r["mode"] == "loop"]
    if rseed:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        for ax, tag in zip(axes, tags):
            cells = sorted(set((float(r["temp"]), float(r["r"]), int(r["prompt_idx"])) for r in rseed if r["tag"] == tag))
            xpos = np.arange(len(cells)); width = .2
            for j, (label, color) in enumerate((("trained", "#4d4d4d"), ("random 7101", "#1f77b4"),
                                                ("random 7102", "#d62728"), ("random 7103", "#2ca02c"))):
                vals = []
                for temp, r, pi in cells:
                    if label == "trained":
                        base = []
                        for ph in ("temp", "temp_mp", "temp_mp2"):
                            base += [x for x in rows if x["phase"] == ph and x["tag"] == tag and x["mode"] == "loop"
                                     and int(x["seed"]) == 7101 and int(x["prompt_idx"]) == pi
                                     and np.isclose(float(x["temp"]), temp) and np.isclose(float(x["r"]), r)]
                        vals.append(med([x["win_T400"] for x in base]) if base else np.nan)
                    else:
                        seed = int(label.split()[-1])
                        ph = "rand_init" if seed == 7101 else "rand_init_seed"
                        base = [x for x in rows if x["phase"] == ph and x["tag"] == tag and x["mode"] == "loop"
                                and int(x["seed"]) == seed and int(x["prompt_idx"]) == pi
                                and np.isclose(float(x["temp"]), temp) and np.isclose(float(x["r"]), r)]
                        vals.append(med([x["win_T400"] for x in base]) if base else np.nan)
                ax.bar(xpos + (j - 1.5) * width, vals, width=width, color=color, label=label)
            ax.set_xticks(xpos)
            ax.set_xticklabels([f"θ={t:g}\nr={r:g}\np{pi}" for t, r, pi in cells], fontsize=7)
            ax.set_ylim(0, 1.05); ax.set_ylabel("LOOP window-diverged fraction")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.suptitle("Random-weight seed replication at selected cells", y=.995)
        ea.save(fig, figdir / "final_rand_init_seed.png")

    # Independent higher-direction Spark confirmation of selected temperature cells.
    confirm = [r for r in rows if r["phase"] == "temp_confirm"]
    if confirm:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
        for ax, tag in zip(axes, tags):
            sub = [r for r in confirm if r["tag"] == tag]
            if not sub:
                ax.text(.5, .5, "no confirmation runs", ha="center", va="center", transform=ax.transAxes)
            for r in sub:
                base = next((x for x in rows if x["phase"] == "temp" and x["tag"] == tag
                             and np.isclose(float(x["temp"]), float(r["temp"]))
                             and np.isclose(float(x["r"]), float(r["r"]))), None)
                if base is None:
                    continue
                ax.scatter(float(base["win_T400"]), float(r["win_T400"]), s=48,
                           color=plt.cm.viridis(np.log10(float(r["temp"]) / .05) / np.log10(4 / .05)),
                           edgecolor="black", linewidth=.4, zorder=3)
                ax.annotate(f"θ={float(r['temp']):g}, r={float(r['r']):g}",
                            (float(base["win_T400"]), float(r["win_T400"])),
                            textcoords="offset points", xytext=(4, 4), fontsize=6.5)
            ax.plot([0, 1], [0, 1], "k--", lw=.8, alpha=.5)
            ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("x11 companion window-diverged fraction")
            ax.set_ylabel("Spark K=16 window-diverged fraction")
            ax.set_title(PRETTY[tag])
        fig.suptitle("Independent higher-direction confirmation of temperature regimes (T=400 prefix)", y=.995)
        ea.save(fig, figdir / "final_temp_confirm.png")

        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        for r in confirm:
            base = next((x for x in rows if x["phase"] == "temp" and x["tag"] == r["tag"]
                         and np.isclose(float(x["temp"]), float(r["temp"]))
                         and np.isclose(float(x["r"]), float(r["r"]))), None)
            if base is None or not np.isfinite(float(base["med_first"])) or not np.isfinite(float(r["med_first"])):
                continue
            x, y = float(base["med_first"]), float(r["med_first"])
            ax.scatter(x, y, s=48, edgecolor="black", linewidth=.4, zorder=3)
            ax.annotate(f"{r['tag'].split('_')[0]} θ={float(r['temp']):g}, r={float(r['r']):g}",
                        (x, y), textcoords="offset points", xytext=(4, 4), fontsize=6.5)
        lim = [1, 1000]
        ax.plot(lim, lim, "k--", lw=.8, alpha=.5)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("x11 median first-flip step")
        ax.set_ylabel("Spark K=16 median first-flip step")
        ax.set_title("Latency replication at finite first-flip cells")
        ea.save(fig, figdir / "final_temp_confirm_latency.png")


def rR_figures(rows, figdir, plt):
    tags = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32"]
    rr = [r for r in rows if r["phase"] in ("rR", "rR_extra", "rR_extra2")]
    for quantity, title, name, cmap in [
        ("win_frac", "Window-diverged fraction", "rR_phase_maps", "viridis"),
        ("med_window_end", "Median step completing 25-in-50 window", "rR_latency_maps", "magma"),
    ]:
        fig, axes = plt.subplots(3, 2, figsize=(12, 11.2))
        for i, tag in enumerate(tags):
            for j, mode in enumerate(("ar", "loop")):
                ax = axes[i, j]
                sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
                Rs = sorted(set(int(r["R"]) for r in sub)); radii = sorted(set(float(r["r"]) for r in sub))
                M = np.full((len(Rs), len(radii)), np.nan)
                for a, R in enumerate(Rs):
                    for b, r in enumerate(radii):
                        M[a, b] = med([x[quantity] for x in sub if int(x["R"]) == R and float(x["r"]) == r])
                im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap)
                ax.set_xticks(range(len(radii))); ax.set_xticklabels([f"{x:g}" for x in radii], rotation=45)
                ax.set_yticks(range(len(Rs))); ax.set_yticklabels(Rs)
                ax.set_xlabel("radius r"); ax.set_ylabel("loop count R"); ax.set_title(f"{PRETTY[tag]} — {mode.upper()}")
                for a in range(len(Rs)):
                    for b in range(len(radii)):
                        if np.isfinite(M[a,b]):
                            val = f"{M[a,b]:.2f}" if quantity == "win_frac" else f"{M[a,b]:.0f}"
                            ax.text(b, a, val, ha="center", va="center", fontsize=7,
                                    color="white" if (quantity == "win_frac" and M[a,b] < .55) or (quantity != "win_frac" and M[a,b] < np.nanmax(M)*.55) else "black")
                fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
        fig.suptitle(title + " over radius and loop count", y=.995)
        ea.save(fig, figdir / f"final_{name}.png")

    # Line plots.
    fig, axes = plt.subplots(3, 2, figsize=(12, 11.2))
    for i, tag in enumerate(tags):
        for j, mode in enumerate(("ar", "loop")):
            ax = axes[i, j]
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            for r in sorted(set(float(x["r"]) for x in sub)):
                Rs = sorted(set(int(x["R"]) for x in sub if float(x["r"]) == r))
                vals = [med([x["win_frac"] for x in sub if float(x["r"]) == r and int(x["R"]) == R]) for R in Rs]
                ax.plot(Rs, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
            ax.set_ylim(-.03, 1.03); ax.set_xlabel("loop count R"); ax.set_ylabel("window-diverged fraction")
            ax.set_title(f"{PRETTY[tag]} — {mode.upper()}"); ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("Divergence versus loop count at fixed radius", y=.995)
    ea.save(fig, figdir / "final_rR_lines.png")

    # Pass growth.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, tag in zip(axes, tags):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop"]
        for r in sorted(set(float(x["r"]) for x in sub)):
            Rs = sorted(set(int(x["R"]) for x in sub if float(x["r"]) == r))
            for when, ls in (("t0", "-"), ("tend", "--")):
                vals = [med([x[f"pass_growth_{when}"] for x in sub if float(x["r"]) == r and int(x["R"]) == R]) for R in Rs]
                ax.plot(Rs, vals, ls, marker="o", ms=3.5, lw=1.3, label=f"r={r:g} {when}")
        ax.set_xlabel("loop count R"); ax.set_ylabel("geometric-mean pass growth")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=6.2, ncol=2)
    fig.suptitle("Within-token amplification over radius and loop count", y=.995)
    ea.save(fig, figdir / "final_rR_pass_growth.png")

    # End-to-end hidden-state gain, to distinguish token resets from contraction.
    fig, axes = plt.subplots(3, 2, figsize=(12, 11.2))
    for i, tag in enumerate(tags):
        for j, mode in enumerate(("ar", "loop")):
            ax = axes[i, j]
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            for r in sorted(set(float(x["r"]) for x in sub)):
                Rs = sorted(set(int(x["R"]) for x in sub if float(x["r"]) == r))
                vals = [med([x["amp"] for x in sub if float(x["r"]) == r and int(x["R"]) == R]) for R in Rs]
                ax.plot(Rs, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
            ax.set_yscale("log"); ax.set_xlabel("loop count R")
            ax.set_ylabel("hidden-state amplification dh(T-1)/dh(0)")
            ax.set_title(f"{PRETTY[tag]} — {mode.upper()}")
            ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("End-to-end hidden-state gain over radius and loop count", y=.995)
    ea.save(fig, figdir / "final_rR_hidden_gain.png")

    # Ouro exit diagnostics.
    ouro = ["ouro14_fp32", "ouro26_fp32"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tag in zip(axes, ouro):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop"]
        for R in sorted(set(int(x["R"]) for x in sub)):
            radii = sorted(set(float(x["r"]) for x in sub if int(x["R"]) == R))
            vals = [med([x["exit_exp_ref"] for x in sub if int(x["R"]) == R and float(x["r"]) == r]) for r in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, label=f"R={R}")
        ax.set_xscale("log"); ax.set_xlabel("radius r"); ax.set_ylabel("mean expected exit-pass index")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Ouro adaptive-exit diagnostics (total pass count fixed)", y=.995)
    ea.save(fig, figdir / "final_rR_exit.png")


def match_figures(rows, root, figdir, plt):
    rr = [r for r in rows if r["phase"] == "match"]
    if not rr:
        return
    tags = ["inkling_bf16", "inkling_base_bf16"]
    for quantity, title, name, cmap in [
        ("win_frac", "Window-diverged fraction", "match_win_phase", "viridis"),
        ("med_window_end", "Median step completing 25-in-50 window", "match_latency_phase", "magma"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
        for ax, (tag, mode) in zip(axes.ravel(), [(t, m) for t in tags for m in ("ar", "loop")]):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            Rs = sorted(set(int(r["R"]) for r in sub)); radii = sorted(set(float(r["r"]) for r in sub))
            M = np.full((len(Rs), len(radii)), np.nan)
            for i, R in enumerate(Rs):
                for j, r in enumerate(radii):
                    M[i, j] = med([x[quantity] for x in sub if int(x["R"]) == R and float(x["r"]) == r])
            im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap)
            ax.set_xticks(range(len(radii))); ax.set_xticklabels([f"{x:g}" for x in radii])
            ax.set_yticks(range(len(Rs))); ax.set_yticklabels(Rs)
            ax.set_xlabel("radius r"); ax.set_ylabel("loop count R")
            ax.set_title(f"{MATCH_PRETTY[tag]} — {mode.upper()}")
            for i in range(len(Rs)):
                for j in range(len(radii)):
                    if np.isfinite(M[i,j]):
                        val = f"{M[i,j]:.2f}" if quantity == "win_frac" else f"{M[i,j]:.0f}"
                        ax.text(j, i, val, ha="center", va="center", fontsize=7,
                                color="white" if (quantity == "win_frac" and M[i,j] < .55) or (quantity != "win_frac" and M[i,j] < np.nanmax(M)*.55) else "black")
            fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
        fig.suptitle(title + " — matched Inkling trained vs Base", y=.995)
        ea.save(fig, figdir / f"final_{name}.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mode in zip(axes, ("ar", "loop")):
        for tag, ls in (("inkling_bf16", "-"), ("inkling_base_bf16", "--")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            for R in sorted(set(int(r["R"]) for r in sub)):
                radii = sorted(set(float(r["r"]) for r in sub if int(r["R"]) == R))
                vals = [med([r["win_frac"] for r in sub if int(r["R"]) == R and float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, ls, marker="o", ms=3.5, lw=1.4, label=f"{MATCH_PRETTY[tag]} R={R}")
        ax.set_xlabel("radius r"); ax.set_ylabel("window-diverged fraction"); ax.set_ylim(-.03, 1.03)
        ax.set_title(mode.upper()); ax.legend(frameon=False, fontsize=6.8, ncol=2)
    fig.suptitle("Matched trained/Base divergence versus radius and loop count", y=.995)
    ea.save(fig, figdir / "final_match_trained_base_win.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mode in zip(axes, ("ar", "loop")):
        for tag, color in (("inkling_bf16", "#1f77b4"), ("inkling_base_bf16", "#d62728")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            p0 = {(float(r["r"]), int(r["R"])): float(r["win_frac"]) for r in sub if int(r["prompt_idx"]) == 0}
            p1 = {(float(r["r"]), int(r["R"])): float(r["win_frac"]) for r in sub if int(r["prompt_idx"]) == 1}
            keys = sorted(set(p0) & set(p1))
            if keys:
                ax.scatter([p0[k] for k in keys], [p1[k] for k in keys], s=32, alpha=.8,
                           color=color, label=MATCH_PRETTY[tag])
        ax.plot([0, 1], [0, 1], "k--", lw=.8, alpha=.5)
        ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("prompt 0 window-diverged fraction")
        ax.set_ylabel("prompt 1 window-diverged fraction")
        ax.set_title(mode.upper()); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Prompt consistency of matched Inkling runs", y=.995)
    ea.save(fig, figdir / "final_match_prompt_consistency.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for ax, (tag, when) in zip(axes.ravel(), [(t, w) for t in tags for w in ("t0", "tend")]):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop"]
        for r in sorted(set(float(x["r"]) for x in sub)):
            Rs = sorted(set(int(x["R"]) for x in sub if float(x["r"]) == r))
            vals = [med([x[f"pass_growth_{when}"] for x in sub if float(x["r"]) == r and int(x["R"]) == R]) for R in Rs]
            ax.plot(Rs, vals, marker="o", ms=3.5, lw=1.4, label=f"r={r:g}")
        ax.set_xlabel("loop count R"); ax.set_ylabel("geometric-mean pass growth")
        ax.set_title(f"{MATCH_PRETTY[tag]} — {when}"); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Matched within-token pass amplification", y=.995)
    ea.save(fig, figdir / "final_match_pass_growth.png")

    # Layer x pass at r=30 R=3 prompt 0 LOOP.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tag in zip(axes, tags):
        p = root / tag / "p0" / "match" / "r30" / "R3" / "p0" / "loop" / "softloop.npz"
        if not p.exists():
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        z = np.load(p, allow_pickle=True)
        M = np.log10(np.maximum(np.median(z["dh_lp"].astype(float)[:, :, :, 0], axis=0), 1e-12))
        layers = z["layers"].tolist()
        im = ax.imshow(M, aspect="auto", cmap="magma")
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"p{x}" for x in range(M.shape[1])])
        ax.set_yticks(range(len(layers))); ax.set_yticklabels(layers, fontsize=7)
        ax.set_xlabel("loop pass"); ax.set_ylabel("physical layer")
        ax.set_title(f"{MATCH_PRETTY[tag]} — r=30, R=3")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.02, label="log10 median dh")
    fig.suptitle("Matched layer-by-pass response at token 0", y=.995)
    ea.save(fig, figdir / "final_match_layer_pass.png")

    # Zero-radius bfloat16 floor across loop count and prompt.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tag in zip(axes, tags):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop" and float(r["r"]) == 0]
        Rs = sorted(set(int(r["R"]) for r in sub)); prompts = sorted(set(int(r["prompt_idx"]) for r in sub))
        M = np.full((len(Rs), len(prompts)), np.nan)
        for i, R in enumerate(Rs):
            for j, pi in enumerate(prompts):
                M[i, j] = med([x["win_frac"] for x in sub if int(x["R"]) == R and int(x["prompt_idx"]) == pi])
        im = ax.imshow(M, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(prompts))); ax.set_xticklabels([f"p{p}" for p in prompts])
        ax.set_yticks(range(len(Rs))); ax.set_yticklabels(Rs)
        ax.set_xlabel("prompt"); ax.set_ylabel("loop count R")
        ax.set_title(MATCH_PRETTY[tag])
        for i in range(len(Rs)):
            for j in range(len(prompts)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if M[i, j] < .55 else "black")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
    fig.suptitle("Zero-radius bfloat16 divergence is pervasive across R and prompt", y=.995)
    ea.save(fig, figdir / "final_match_zero_radius_maps.png")

    # Zero-radius bfloat16 numerical floor versus resolved FP32 perturbations.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    specs = [
        ("Inkling trained bf16 r=0", root / "inkling_bf16" / "p0" / "match" / "r0" / "R3" / "p0" / "loop" / "softloop.npz", "#1f77b4", "-"),
        ("Inkling Base bf16 r=0", root / "inkling_base_bf16" / "p0" / "match" / "r0" / "R3" / "p0" / "loop" / "softloop.npz", "#d62728", "-"),
        ("Inkling trained FP32 r=.001", root / "inkling_fp32" / "p0" / "fine_r" / "r0.001" / "loop" / "softloop.npz", "#1f77b4", "--"),
        ("Inkling Base FP32 r=.001", root / "inkling_base_fp32" / "p0" / "fine_r" / "r0.001" / "loop" / "softloop.npz", "#d62728", "--"),
    ]
    for label, p, color, ls in specs:
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        dh = np.median(z["dh_read"].astype(float), axis=0)
        axes[0].plot(np.arange(1, len(dh) + 1), dh, color=color, ls=ls, lw=1.5, label=label)
        fl = z["flips"].astype(bool)
        first = np.sort(np.where(fl.any(axis=1), fl.argmax(axis=1), fl.shape[1] + 1))
        if first.size:
            axes[1].step(np.r_[0, first], np.arange(len(first) + 1) / len(first), where="post",
                         color=color, ls=ls, lw=1.5, label=label)
    axes[0].set_xscale("symlog", linthresh=10); axes[0].set_yscale("log")
    axes[0].set_xlabel("generated-token step"); axes[0].set_ylabel("median readout distance dh(t)")
    axes[1].set_xscale("symlog", linthresh=10); axes[1].set_ylim(0, 1.03)
    axes[1].set_xlabel("first flip step"); axes[1].set_ylabel("fraction of perturbation rows")
    axes[0].set_title("Hidden-state separation"); axes[1].set_title("First-flip ECDF")
    axes[0].legend(frameon=False, fontsize=6.8); axes[1].legend(frameon=False, fontsize=6.8)
    fig.suptitle("Zero-radius bfloat16 floor versus resolved FP32 perturbations", y=.995)
    ea.save(fig, figdir / "final_inkling_zero_radius_floor.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, quantity, ylabel in ((axes[0], "uniq_top1", "unique reference top-1 tokens"),
                                  (axes[1], "rqa_det", "readout RP DET")):
        for tag, color in (("inkling_bf16", "#1f77b4"), ("inkling_base_bf16", "#d62728")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == "loop" and int(r["R"]) == 3]
            radii = sorted(set(float(r["r"]) for r in sub))
            vals = [med([r[quantity] for r in sub if float(r["r"]) == x]) for x in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, color=color, label=MATCH_PRETTY[tag])
        ax.set_xlabel("radius r"); ax.set_ylabel(ylabel); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Matched reference-token and recurrence summaries (R=3)", y=.995)
    ea.save(fig, figdir / "final_match_token_rqa.png")


MATCH_PRETTY = {"inkling_bf16": "Inkling trained", "inkling_base_bf16": "Inkling Base"}


def inkling_fp32_figures(rows, figdir, plt):
    tags = ["inkling_fp32", "inkling_base_fp32"]
    rr = [r for r in rows if r["tag"] in tags and r["phase"] in ("fine", "ultrafine")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for ax, (tag, mode) in zip(axes.ravel(), [(t, m) for t in tags for m in ("ar", "loop")]):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
        radii = sorted(set(float(r["r"]) for r in sub))
        for H, alpha in zip(HORIZONS, [.35, .5, .7, .85, 1.0]):
            vals = [med([r[f"win_T{H}"] for r in sub if float(r["r"]) == x]) for x in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, alpha=alpha, label=f"T={H}")
        ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("radius r"); ax.set_ylabel("window-diverged fraction")
        ax.set_title(f"{PRETTY[tag]} — {mode.upper()}"); ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.suptitle("Inkling FP32 trained versus Base — horizon-resolved divergence", y=.995)
    ea.save(fig, figdir / "final_inkling_fp32_horizon.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mode in zip(axes, ("ar", "loop")):
        for tag, color in (("inkling_fp32", "#1f77b4"), ("inkling_base_fp32", "#d62728")):
            sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
            radii = sorted(set(float(r["r"]) for r in sub))
            for quantity, ls, label in (("med_first", "-", "first flip"),
                                        ("med_window_end", "--", "window complete")):
                vals = [med([r[quantity] for r in sub if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, ls, marker="o", ms=3.5, lw=1.5, color=color, label=f"{PRETTY[tag]} {label}")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("radius r"); ax.set_ylabel("steps from prompt"); ax.set_title(mode.upper())
        ax.legend(frameon=False, fontsize=6.8, ncol=2)
    fig.suptitle("Inkling FP32 trained versus Base — latency", y=.995)
    ea.save(fig, figdir / "final_inkling_fp32_latency.png")

    # Seed replication at the resolved r=.001 FP32 regime.
    reps = [r for r in rows if r["phase"] == "seed_rep"]
    if reps:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
        for j, mode in enumerate(("ar", "loop")):
            for tag, color in (("inkling_fp32", "#1f77b4"), ("inkling_base_fp32", "#d62728")):
                vals, first = [], []
                for seed in (7101, 7102, 7103):
                    if seed == 7101:
                        x = next((r for r in rr if r["tag"] == tag and r["mode"] == mode
                                  and float(r["r"]) == .001 and int(r["seed"]) == seed), None)
                    else:
                        x = next((r for r in reps if r["tag"] == tag and r["mode"] == mode
                                  and int(r["seed"]) == seed), None)
                    if x is None:
                        continue
                    vals.append((seed, float(x["win_T800"])))
                    if np.isfinite(float(x["med_first"])):
                        first.append((seed, float(x["med_first"])))
                if vals:
                    axes[0, j].plot([x for x, _ in vals], [y for _, y in vals], marker="o", ms=4,
                                    lw=1.4, color=color, label=PRETTY[tag])
                if first:
                    axes[1, j].plot([x for x, _ in first], [y for _, y in first], marker="o", ms=4,
                                    lw=1.4, color=color, label=PRETTY[tag])
            axes[0, j].set_ylim(-.03, 1.03); axes[0, j].set_ylabel("window-diverged fraction")
            axes[1, j].set_yscale("symlog", linthresh=10); axes[1, j].set_ylabel("median first flip")
            axes[0, j].set_title(mode.upper())
            for ax in axes[:, j]:
                ax.set_xticks([7101, 7102, 7103]); ax.set_xlabel("perturbation seed")
                ax.legend(frameon=False, fontsize=7)
        fig.suptitle("Inkling FP32 seed replication at r=.001", y=.995)
        ea.save(fig, figdir / "final_inkling_seed_replication.png")


def mp_radius_figures(rows, figdir, plt):
    rr = [r for r in rows if r["phase"] in ("fine", "mp", "mp_radius")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for ax, (tag, mode) in zip(axes.ravel(), [(t, m) for t in ("ouro14_fp32", "ouro26_fp32") for m in ("ar", "loop")]):
        sub = [r for r in rr if r["tag"] == tag and r["mode"] == mode]
        for pi, marker in ((0, "o"), (1, "s"), (2, "^"), (3, "D"), (4, "v")):
            ss = [r for r in sub if int(r["prompt_idx"]) == pi]
            if not ss:
                continue
            radii = sorted(set(float(r["r"]) for r in ss))
            vals = [med([r["win_T800"] for r in ss if float(r["r"]) == x]) for x in radii]
            ax.plot(radii, vals, marker=marker, ms=3.5, lw=1.3, label=f"prompt {pi}")
        ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("radius r"); ax.set_ylabel("window-diverged fraction at run horizon")
        ax.set_title(f"{PRETTY[tag]} — {mode.upper()}"); ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Prompt replication of the radius threshold", y=.995)
    ea.save(fig, figdir / "final_mp_radius_prompts.png")


def margin_figures(rows, root, figdir, plt):
    selections = [
        ("ouro14_fp32", "temp_sweep/T0.05/r0.1", 0.05, "Ouro-1.4B theta=.05 r=.1"),
        ("ouro14_fp32", "temp_sweep/T0.25/r0.01", 0.25, "Ouro-1.4B theta=.25 r=.01"),
        ("ouro14_fp32", "temp_sweep/T1/r0.1", 1.0, "Ouro-1.4B theta=1 r=.1"),
        ("ouro26_fp32", "temp_sweep/T0.5/r0.001", 0.5, "Ouro-2.6B theta=.5 r=.001"),
        ("ouro26_fp32", "temp_sweep/T1/r0.001", 1.0, "Ouro-2.6B theta=1 r=.001"),
        ("ouro14_fp32", "temp_sweep/T2/r0.1", 2.0, "Ouro-1.4B theta=2 r=.1"),
        ("ouro26_fp32", "temp_sweep/T2/r0.001", 2.0, "Ouro-2.6B theta=2 r=.001"),
        ("inkling_fp32", "fine_r/r0.001", 1.0, "Inkling trained r=.001"),
        ("inkling_base_fp32", "fine_r/r0.001", 1.0, "Inkling Base r=.001"),
        ("huginn_fp32", "ultrafine_r/r1e-08", 1.0, "Huginn r=1e-8"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.8))
    for ax, (tag, sub, temp, title) in zip(axes.ravel(), selections):
        p = root / tag / "p0" / sub / "loop" / "softloop.npz"
        if not p.exists():
            ax.text(.5, .5, "no data", ha="center", transform=ax.transAxes); continue
        z = np.load(p, allow_pickle=True)
        m = z["m_ref"].astype(float) / temp
        dh = np.median(z["dh_read"].astype(float), axis=0)
        frac = float(np.mean(m < 1))
        ax.plot(np.arange(len(m)), m, color="#1f77b4", lw=1.0, label="margin / theta")
        ax.axhline(1, color="#1f77b4", ls="--", lw=.7, alpha=.5)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel("step"); ax.set_ylabel("reference margin / theta", color="#1f77b4")
        ax.tick_params(axis="y", labelcolor="#1f77b4")
        ax2 = ax.twinx()
        ax2.plot(np.arange(len(dh)), dh, color="#2ca02c", lw=1.0, alpha=.8)
        ax2.set_yscale("log"); ax2.set_ylabel("median dh(t)", color="#2ca02c")
        ax2.tick_params(axis="y", labelcolor="#2ca02c")
        ax.set_title(f"{title}\nfrac(m/theta<1)={frac:.2f}", fontsize=8.5)
    fig.suptitle("Margin regulation and perturbation growth in selected slow regimes", y=.995)
    ea.save(fig, figdir / "final_margin_regulation.png")


def fsle_figures(rows, root, figdir, plt):
    selections = [
        ("ouro14_fp32", "ultrafine_r/r3e-10", "Ouro-1.4B"),
        ("ouro26_fp32", "ultrafine_r/r3e-10", "Ouro-2.6B"),
        ("huginn_fp32", "ultrafine_r/r1e-08", "Huginn-0125"),
        ("inkling_fp32", "fine_r/r0.001", "Inkling trained"),
        ("inkling_base_fp32", "fine_r/r0.001", "Inkling Base"),
        ("sensenova_fp32", "fine_r/r0.001", "SenseNova"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    S = np.array([2, 4, 8, 16, 32, 64], float)
    for tag, sub, label in selections:
        p = root / tag / "p0" / sub / "loop" / "softloop.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        dm = np.median(z["dh_read"].astype(float), axis=0)
        if dm[0] <= 1e-30:
            continue
        ts = []
        for s in S:
            hit = np.flatnonzero(dm >= s * dm[0])
            ts.append(hit[0] + 1 if hit.size else np.nan)
        ts = np.asarray(ts, float)
        vals = np.log(S) / ts
        ax.plot(np.log(S), vals, marker="o", ms=4, lw=1.5, label=label)
        missing = ~np.isfinite(vals)
        if missing.any():
            ax.scatter(np.log(S)[missing], np.full(missing.sum(), np.nanmin(vals) * .9),
                       marker="x", color="grey", s=30)
    ax.set_xlabel("log amplification factor S")
    ax.set_ylabel("finite-scale exponent log(S) / t_S")
    ax.set_title("Finite-scale growth before saturation (selected LOOP runs)")
    ax.legend(frameon=False, fontsize=8)
    ea.save(fig, figdir / "final_fsle.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(REPO / "results" / "looped_expanded"))
    ap.add_argument("--summary", default=None)
    ap.add_argument("--fig-dir", default=str(REPO / "results" / "looped_expanded" / "final_figures"))
    args = ap.parse_args()
    root = Path(args.runs_root)
    if args.summary is None:
        args.summary = root / "analysis" / "expanded_summary.csv"
    figdir = Path(args.fig_dir); figdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.summary)
    print("rows", len(rows))
    plt = ea.setup_mpl()
    fine_figures(rows, root, figdir, plt)
    temp_figures(rows, figdir, plt)
    rR_figures(rows, figdir, plt)
    match_figures(rows, root, figdir, plt)
    inkling_fp32_figures(rows, figdir, plt)
    mp_radius_figures(rows, figdir, plt)
    margin_figures(rows, root, figdir, plt)
    fsle_figures(rows, root, figdir, plt)
    print("wrote final figures to", figdir)


if __name__ == "__main__":
    main()
