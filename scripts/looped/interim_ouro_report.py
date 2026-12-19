"""Build an interim Ouro-only PDF update from the expanded fine/ultrafine data."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "results" / "looped_expanded"
FIG = ROOT / "figures"
OUT = REPO / "looped_report"
OUT_FIG = OUT / "figures"
TAGS = ["ouro14_fp32", "ouro26_fp32"]
PRETTY = {"ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B"}
COLORS = {"ar": "#1f77b4", "loop": "#2ca02c"}
HORIZONS = [50, 100, 200, 400, 800]


def med(vals):
    a = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    return float(np.median(a)) if a else float("nan")


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 160, "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8,
                         "axes.grid": True, "grid.alpha": .22, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def save(fig, path, plt):
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def select(rows, tag):
    rr = [r for r in rows if r["tag"] == tag and r["mode"] == "loop" and r["phase"] in ("fine", "ultrafine") and float(r["r"]) > 0]
    clean = [r for r in rr if not int(r.get("floor_flag", 0) or 0)]
    unique = [r for r in clean if sum(1 for x in rr if x["response_sig"] == r["response_sig"]) == 1]
    return min(unique or clean or rr, key=lambda r: abs(float(r["win_T800"]) - .5))


def run_path(tag, r, mode):
    for sub in ("fine_r", "ultrafine_r"):
        p = ROOT / tag / "p0" / sub / f"r{r:g}" / mode / "softloop.npz"
        if p.exists():
            return p
    raise FileNotFoundError((tag, r, mode))


def main():
    rows = list(csv.DictReader(open(ROOT / "analysis" / "expanded_summary.csv", encoding="utf-8")))
    fine = [r for r in rows if r["phase"] in ("fine", "ultrafine")]
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plt = setup()

    # Horizon curves.
    for mode in ("ar", "loop"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, tag in zip(axes, TAGS):
            rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
            radii = sorted(set(float(r["r"]) for r in rr))
            for H, alpha in zip(HORIZONS, [.35, .5, .7, .85, 1.0]):
                vals = [med([r[f"win_T{H}"] for r in rr if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, alpha=alpha, label=f"T={H}")
            ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("window-diverged fraction")
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, ncol=2, fontsize=7.5)
        fig.suptitle(f"{mode.upper()} divergence depends on generation horizon", y=.995)
        save(fig, OUT_FIG / f"interim_{mode}_horizon.png", plt)

    # Latency.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, tag in zip(axes, TAGS):
        rr = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and float(r["r"]) > 0]
        radii = sorted(set(float(r["r"]) for r in rr))
        for key, label, color in [("med_first", "first flip", "#2ca02c"),
                                  ("med_window_end", "25-in-50 window complete", "#9467bd")]:
            vals = [med([r[key] for r in rr if float(r["r"]) == x]) for x in radii]
            q1 = [med([r["first_q25"] if key == "med_first" else r["window_q25"] for r in rr if float(r["r"]) == x]) for x in radii]
            q3 = [med([r["first_q75"] if key == "med_first" else r["window_q75"] for r in rr if float(r["r"]) == x]) for x in radii]
            ax.plot(radii, vals, marker="o", ms=3.5, lw=1.5, color=color, label=label)
            ax.fill_between(radii, q1, q3, color=color, alpha=.12)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("steps from prompt")
        ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle("Closed-loop latency in the fine and ultrafine grids", y=.995)
    save(fig, OUT_FIG / "interim_loop_latency.png", plt)

    # Selected hidden-state curves.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    selected = {}
    for ax, tag in zip(axes, TAGS):
        r = select(rows, tag); selected[tag] = r
        for mode in ("ar", "loop"):
            z = np.load(run_path(tag, float(r["r"]), mode), allow_pickle=True)
            dh = np.median(z["dh_read"].astype(float), axis=0)
            ax.plot(np.arange(1, len(dh) + 1), dh, color=COLORS[mode], lw=1.6, label=mode.upper())
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
        ax.set_xlabel("generated-token step"); ax.set_ylabel("median readout distance dh(t)")
        ax.set_title(f"{PRETTY[tag]} — r={float(r['r']):g}"); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Selected non-saturated regimes — AR versus LOOP", y=.995)
    save(fig, OUT_FIG / "interim_selected_dh.png", plt)

    # ECDFs.
    for kind in ("first", "window"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, tag in zip(axes, TAGS):
            r = selected[tag]
            for mode in ("ar", "loop"):
                z = np.load(run_path(tag, float(r["r"]), mode), allow_pickle=True)
                fl = z["flips"].astype(bool)
                if kind == "first":
                    v = np.sort(fl.argmax(axis=1)[fl.any(axis=1)])
                else:
                    K, T = fl.shape
                    c = np.concatenate([np.zeros((K, 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
                    hit = (c[:, 50:] - c[:, :-50]) >= 25
                    v = []
                    for k in range(K):
                        idx = np.flatnonzero(hit[k])
                        if idx.size:
                            v.append(idx[0] + 49)
                    v = np.sort(np.asarray(v, int))
                if v.size:
                    ax.step(np.r_[0, v], np.arange(len(v) + 1) / len(v), where="post",
                            color=COLORS[mode], lw=1.7, label=mode.upper())
            ax.set_xscale("symlog", linthresh=10); ax.set_ylim(0, 1.03)
            ax.set_xlabel("first flip step" if kind == "first" else "step completing a 25-in-50 window")
            ax.set_ylabel("fraction of perturbation rows")
            ax.set_title(f"{PRETTY[tag]} — r={float(r['r']):g}"); ax.legend(frameon=False, fontsize=8)
        fig.suptitle("Time to first token flip" if kind == "first" else "Time to sustained token divergence", y=.995)
        save(fig, OUT_FIG / f"interim_{kind}_ecdf.png", plt)

    # Pass growth and initial-response plateaus.
    for quantity, ylabel, name in [("pass_growth_t0", "geometric-mean pass growth at t=0", "pass_growth"),
                                    ("dh_0", "median dh(0)", "dh0_plateau")]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, tag in zip(axes, TAGS):
            for mode in ("ar", "loop"):
                rr = [r for r in fine if r["tag"] == tag and r["mode"] == mode and float(r["r"]) > 0]
                radii = sorted(set(float(r["r"]) for r in rr))
                vals = [med([r[quantity] for r in rr if float(r["r"]) == x]) for x in radii]
                ax.plot(radii, vals, marker="o", ms=3.5, lw=1.4, color=COLORS[mode], label=mode.upper())
            ax.set_xscale("log"); ax.set_xlabel("requested radius r"); ax.set_ylabel(ylabel)
            if quantity == "dh_0":
                ax.set_yscale("symlog", linthresh=1e-8)
            ax.set_title(PRETTY[tag]); ax.legend(frameon=False, fontsize=8)
        fig.suptitle("Within-token pass amplification" if quantity == "pass_growth_t0" else "Initial-response plateaus", y=.995)
        save(fig, OUT_FIG / f"interim_{name}.png", plt)

    md = f"""# Looped language models: interim Ouro fine-radius update

This PDF update uses the new \(T=800\), \(K=32\) fine and ultrafine Ouro runs. It replaces the saturated five-mode summary with figures that show where divergence is still developing. The full expanded report will add Huginn, SenseNova, Inkling trained/Base, radius × loop-count, prompt-replication, and temperature results.

## Selected regimes

| Model | selected r | LOOP window fraction | median first flip | median window completion | floor flag |
|---|---|---|---|---|---|
| Ouro-1.4B | {float(selected['ouro14_fp32']['r']):g} | {float(selected['ouro14_fp32']['win_T800']):.3f} | {float(selected['ouro14_fp32']['med_first']):.0f} | {float(selected['ouro14_fp32']['med_window_end']):.0f} | {selected['ouro14_fp32'].get('floor_flag','0')} |
| Ouro-2.6B | {float(selected['ouro26_fp32']['r']):g} | {float(selected['ouro26_fp32']['win_T800']):.3f} | {float(selected['ouro26_fp32']['med_first']):.0f} | {float(selected['ouro26_fp32']['med_window_end']):.0f} | {selected['ouro26_fp32'].get('floor_flag','0')} |

The Ouro-2.6B \(r=10^{{-10}}\) point has 12.5% token divergence but \(dh(0)=0\), so it is flagged as a numerical-floor case and is not selected as a clean slow regime. The selected \(r=3\times10^{{-10}}\) point has a resolved first-step response.

![AR horizon-resolved divergence](looped_report/figures/interim_ar_horizon.png)

**Figure 1.** AR window-diverged fraction versus radius at five horizons. Ouro-1.4B transitions between \(r=0.03\) and \(r=1\); Ouro-2.6B transitions between \(r=1\) and \(r=3\). The horizon changes the measured fraction near the threshold.

![LOOP horizon-resolved divergence](looped_report/figures/interim_loop_horizon.png)

**Figure 2.** LOOP window-diverged fraction versus radius. The ultrafine grid resolves the transition that was invisible in the original saturated campaign. Ouro-1.4B has a three-radius identical-response plateau; Ouro-2.6B has a clean partial-divergence point at \(r=3\times10^{{-10}}\).

![LOOP latency](looped_report/figures/interim_loop_latency.png)

**Figure 3.** Median first flip and median sustained-window completion. Ouro-2.6B provides the slower regime: at \(r=3\times10^{{-10}}\), the median first flip is step 45 and the median 25-in-50 window completes at step 83.

![Selected hidden-state curves](looped_report/figures/interim_selected_dh.png)

**Figure 4.** Hidden-state distance in the selected regimes. LOOP separation grows rapidly in hidden-state space, while token divergence remains partial. This is why token-window fractions and hidden-state growth are reported separately.

![First-flip ECDF](looped_report/figures/interim_first_ecdf.png)

**Figure 5.** Direction-level first-flip distributions. The curves show both when divergence occurs and how many directions ever diverge.

![Window-completion ECDF](looped_report/figures/interim_window_ecdf.png)

**Figure 6.** Direction-level time to sustained divergence. The 50-step window imposes a minimum completion time, so the first-flip ECDF is also shown.

![Pass growth](looped_report/figures/interim_pass_growth.png)

**Figure 7.** Within-token pass amplification across radius. LOOP pass growth is around 1.8 for Ouro-1.4B and around 2 for Ouro-2.6B in the ultrafine grid, while AR remains near one.

![Initial-response plateaus](looped_report/figures/interim_dh0_plateau.png)

**Figure 8.** Initial hidden-state response versus requested radius. Plateaus identify radii that do not produce independently resolved responses and must not be interpreted as a smooth calibration curve.

## What this adds

The new data answer the original criticism directly: the Ouro models do have non-saturated fine-radius regimes, but they occur at extremely small radii and can be separated from numerical-floor artifacts using \(dh(0)\), effective radius, and response signatures. Ouro-2.6B is the clearest example, with 81.25% sustained token divergence at \(r=3\times10^{{-10}}\) and a median first flip at step 45. Ouro-1.4B transitions more sharply and includes an unresolved precision plateau. The next PDF update will add the remaining models and the radius × loop-count and temperature phase maps.
"""
    md_path = REPO / "looped_report_interim.md"
    md_path.write_text(md, encoding="utf-8")
    subprocess.run(["python", str(REPO / "scripts" / "build_looped_pdf.py"), "--src", str(md_path),
                    "--out-dir", str(OUT), "--title", "Looped language models: interim Ouro fine-radius update"], check=True)
    shutil.copy2(OUT / "looped_report_interim.pdf", OUT / "looped_report.pdf")
    print("updated", OUT / "looped_report.pdf")


if __name__ == "__main__":
    main()
