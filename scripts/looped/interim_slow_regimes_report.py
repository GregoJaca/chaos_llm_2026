"""Interim PDF update: Ouro-2.6B temperature regimes and Inkling FP32 slow divergence."""
from __future__ import annotations

import glob
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "results" / "looped_expanded"
OUT = REPO / "looped_report"
OUT_FIG = OUT / "figures"
sys.path.insert(0, str(HERE))
import expanded_analysis as ea


def med(vals):
    a = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    return float(np.median(a)) if a else float("nan")


def main():
    plt = ea.setup_mpl()
    temp_rows = []
    for p in sorted(glob.glob(str(ROOT / "ouro26_fp32/p0/temp_sweep/T*/r*/loop/softloop.npz"))):
        parts = p.replace("\\", "/").split("/")
        temp_rows.append(ea.analyze(p, "temp", "ouro26_fp32", "loop", float(parts[-3][1:]), 4, 0))
    ink_rows = []
    for p in sorted(glob.glob(str(ROOT / "inkling_fp32/p0/ultrafine_r/r*/*/softloop.npz"))):
        parts = p.replace("\\", "/").split("/")
        ink_rows.append(ea.analyze(p, "ultrafine", "inkling_fp32", parts[-2], float(parts[-3][1:]), 3, 0))
    base_rows = []
    for p in sorted(glob.glob(str(ROOT / "inkling_base_fp32/p0/ultrafine_r/r*/*/softloop.npz"))):
        parts = p.replace("\\", "/").split("/")
        base_rows.append(ea.analyze(p, "ultrafine", "inkling_base_fp32", parts[-2], float(parts[-3][1:]), 3, 0))
    prompt_rows = []
    for p in sorted(glob.glob(str(ROOT / "ouro14_fp32/p0/temp_mp/T*/r*/p*/*/softloop.npz"))):
        parts = p.replace("\\", "/").split("/")
        prompt_rows.append(ea.analyze(p, "temp_mp", "ouro14_fp32", parts[-2], float(parts[-4][1:]), 4, int(parts[-3][1:])))
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    # Ouro-2.6B temperature win curve.
    temps = sorted(set(r["temp"] for r in temp_rows)); radii = sorted(set(r["r"] for r in temp_rows))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for r in radii:
        vals = [med([x["win_T400"] for x in temp_rows if x["temp"] == t and x["r"] == r]) for t in temps]
        ax.plot(temps, vals, marker="o", ms=4, lw=1.6, label=f"r={r:g}")
    ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
    ax.set_xlabel("LOOP feedback temperature"); ax.set_ylabel("window-diverged fraction at T=300")
    ax.set_title("Ouro-2.6B — temperature reshapes the divergence regime")
    ax.legend(frameon=False, ncol=3)
    ea.save(fig, OUT_FIG / "interim_slow_temp_win.png")

    # Ouro-2.6B latency: two panels.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, quantity, title in [(axes[0], "med_first", "median first flip"),
                                (axes[1], "med_window_end", "median 25-in-50 completion")]:
        for r in radii:
            vals = [med([x[quantity] for x in temp_rows if x["temp"] == t and x["r"] == r]) for t in temps]
            ax.plot(temps, vals, marker="o", ms=4, lw=1.5, label=f"r={r:g}")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("feedback temperature"); ax.set_ylabel("steps from prompt"); ax.set_title(title)
        ax.legend(frameon=False, ncol=3, fontsize=7.5)
    fig.suptitle("Ouro-2.6B — delayed and partial divergence at intermediate temperature", y=.995)
    ea.save(fig, OUT_FIG / "interim_slow_temp_latency.png")

    # Inkling horizon-resolved AR/LOOP.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    radii_i = sorted(set(r["r"] for r in ink_rows))
    for ax, mode in zip(axes, ("ar", "loop")):
        for H, alpha in zip([50, 100, 200, 400, 800], [.35, .5, .7, .85, 1.0]):
            vals = [med([r[f"win_T{H}"] for r in ink_rows if r["mode"] == mode and r["r"] == x]) for x in radii_i]
            ax.plot(radii_i, vals, marker="o", ms=4, lw=1.5, alpha=alpha, label=f"T={H}")
        ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("window-diverged fraction")
        ax.set_title(f"Inkling-2-Mini FP32 — {mode.upper()}"); ax.legend(frameon=False, ncol=2, fontsize=7.5)
    fig.suptitle("Inkling FP32 removes the bf16 floor and reveals slow divergence", y=.995)
    ea.save(fig, OUT_FIG / "interim_inkling_fp32_horizon.png")

    # Inkling latency.
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
        for quantity, ls, label in (("med_first", "-", "first flip"), ("med_window_end", "--", "window complete")):
            vals = [med([r[quantity] for r in ink_rows if r["mode"] == mode and r["r"] == x]) for x in radii_i]
            ax.plot(radii_i, vals, marker="o", ms=4, lw=1.5, ls=ls, color=color, label=f"{mode.upper()} {label}")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("steps from prompt")
    ax.set_title("Inkling-2-Mini FP32 — slow token divergence in the ultrafine grid")
    ax.legend(frameon=False, ncol=2, fontsize=7.5)
    ea.save(fig, OUT_FIG / "interim_inkling_fp32_latency.png")

    # Inkling selected hidden-state curves at r=1e-5.
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for mode, color in (("ar", "#1f77b4"), ("loop", "#2ca02c")):
        p = ROOT / "inkling_fp32/p0/ultrafine_r/r1e-05" / mode / "softloop.npz"
        z = np.load(p, allow_pickle=True)
        dh = np.median(z["dh_read"].astype(float), axis=0)
        ax.plot(np.arange(1, len(dh) + 1), dh, color=color, lw=1.6, label=mode.upper())
    ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
    ax.set_xlabel("generated-token step"); ax.set_ylabel("median readout distance dh(t)")
    ax.set_title("Inkling-2-Mini FP32 — r=1e-5")
    ax.legend(frameon=False)
    ea.save(fig, OUT_FIG / "interim_inkling_fp32_dh.png")

    # Matched trained/Base Inkling FP32 comparison.
    if base_rows:
        radii_b = sorted(set(r["r"] for r in ink_rows + base_rows))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, mode in zip(axes, ("ar", "loop")):
            for rows, color, label in ((ink_rows, "#1f77b4", "Inkling trained"),
                                       (base_rows, "#d62728", "Inkling Base")):
                vals = [med([r["win_T800"] for r in rows if r["mode"] == mode and r["r"] == x]) for x in radii_b]
                ax.plot(radii_b, vals, marker="o", ms=4, lw=1.6, color=color, label=label)
            ax.set_xscale("log"); ax.set_ylim(-.03, 1.03)
            ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("window-diverged fraction at T=800")
            ax.set_title(f"Matched Inkling FP32 — {mode.upper()}"); ax.legend(frameon=False)
        fig.suptitle("Trained versus Base Inkling on the same ultrafine grid", y=.995)
        ea.save(fig, OUT_FIG / "interim_inkling_base_compare.png")

        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        for rows, color, label in ((ink_rows, "#1f77b4", "Inkling trained"),
                                   (base_rows, "#d62728", "Inkling Base")):
            for quantity, ls, lab in (("med_first", "-", "first flip"),
                                      ("med_window_end", "--", "window complete")):
                vals = [med([r[quantity] for r in rows if r["mode"] == "loop" and r["r"] == x]) for x in radii_b]
                ax.plot(radii_b, vals, marker="o", ms=4, lw=1.5, ls=ls, color=color, label=f"{label} {lab}")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("prompt-embedding radius r"); ax.set_ylabel("steps from prompt")
        ax.set_title("Matched Inkling FP32 LOOP latency")
        ax.legend(frameon=False, ncol=2, fontsize=7.5)
        ea.save(fig, OUT_FIG / "interim_inkling_base_latency.png")

    # Prompt consistency in the Ouro-1.4B temperature grid.
    if prompt_rows:
        temps_p = sorted(set(r["temp"] for r in prompt_rows)); radii_p = sorted(set(r["r"] for r in prompt_rows))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, r in zip(axes, radii_p):
            M = np.full((3, len(temps_p)), np.nan)
            for i, pi in enumerate((0, 1, 2)):
                for j, t in enumerate(temps_p):
                    vals = [x["win_T400"] for x in prompt_rows if x["r"] == r and x["temp"] == t and x["prompt_idx"] == pi]
                    if pi == 0:
                        vals += [x["win_T400"] for x in temp_rows if x["r"] == r and x["temp"] == t]
                    if vals:
                        M[i, j] = med(vals)
            im = ax.imshow(M, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks(range(len(temps_p))); ax.set_xticklabels([f"{t:g}" for t in temps_p], rotation=45)
            ax.set_yticks(range(3)); ax.set_yticklabels(["prompt 0", "prompt 1", "prompt 2"])
            ax.set_xlabel("feedback temperature"); ax.set_title(f"Ouro-1.4B — r={r:g}")
            for i in range(3):
                for j in range(len(temps_p)):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if M[i,j] < .55 else "black")
            fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
        fig.suptitle("Prompt dependence of the temperature-induced divergence regime", y=.995)
        ea.save(fig, OUT_FIG / "interim_prompt_heatmap.png")

        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        for pi, color, label in ((1, "#1f77b4", "prompt 1 vs 0"), (2, "#d62728", "prompt 2 vs 0")):
            xs, ys = [], []
            for t in temps_p:
                for r in radii_p:
                    a = [x["win_T400"] for x in prompt_rows if x["prompt_idx"] == 0 and x["temp"] == t and x["r"] == r]
                    a += [x["win_T400"] for x in temp_rows if x["temp"] == t and x["r"] == r]
                    b = [x["win_T400"] for x in prompt_rows if x["prompt_idx"] == pi and x["temp"] == t and x["r"] == r]
                    if a and b:
                        xs.append(med(a)); ys.append(med(b))
            ax.scatter(xs, ys, s=38, alpha=.8, color=color, label=label)
        ax.plot([0, 1], [0, 1], "k--", lw=.8, alpha=.5)
        ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("prompt 0 window-diverged fraction")
        ax.set_ylabel("replicated-prompt window-diverged fraction")
        ax.set_title("Ouro-1.4B temperature-grid prompt consistency")
        ax.legend(frameon=False)
        ea.save(fig, OUT_FIG / "interim_prompt_scatter.png")

    md = """# Looped language models: slow regimes in temperature and FP32 Inkling

This update adds two results that directly address the saturation problem. Ouro-2.6B has delayed and partial LOOP divergence at intermediate feedback temperature. Inkling-2-Mini in FP32 has slow token divergence at ultrafine radii, while the earlier bfloat16 runs were dominated by a numerical floor.

![Ouro-2.6B temperature win fractions](looped_report/figures/interim_slow_temp_win.png)

**Figure 1.** Ouro-2.6B LOOP window-diverged fraction at \(T=300\) versus temperature. Low temperature suppresses sustained token divergence; intermediate temperature produces delayed or partial divergence; temperature 1.0 is already fast at the larger radii.

![Ouro-2.6B temperature latency](looped_report/figures/interim_slow_temp_latency.png)

**Figure 2.** Ouro-2.6B first-flip and sustained-window latency. At temperature 0.5 and \(r=0.001\), the median first flip is step 252 and the median 25-in-50 window completes at step 278. This is a genuinely slow closed-loop regime.

![Inkling FP32 horizon curves](looped_report/figures/interim_inkling_fp32_horizon.png)

**Figure 3.** Inkling-2-Mini FP32 window divergence versus ultrafine radius. At \(r=10^{-5}\), LOOP reaches 87.5% window divergence and AR reaches 37.5%, but only near the end of the \(T=800\) horizon.

![Inkling FP32 latency](looped_report/figures/interim_inkling_fp32_latency.png)

**Figure 4.** Inkling FP32 latency. At \(r=10^{-5}\), median first flip is step 444 for LOOP and step 657 for AR; LOOP's median sustained window completes at step 471.

![Inkling FP32 hidden-state curves](looped_report/figures/interim_inkling_fp32_dh.png)

**Figure 5.** Inkling FP32 hidden-state distance at \(r=10^{-5}\). The token-level divergence is slow even though hidden-state separation is already substantial.

![Matched Inkling trained and Base](looped_report/figures/interim_inkling_base_compare.png)

**Figure 6.** Matched Inkling trained/Base comparison at identical ultrafine radii. AR remains below the window criterion for Base, while trained Inkling has slow partial AR divergence. In LOOP, Base reaches 100% window divergence with median first flip around 30–48 steps; trained Inkling is much slower at \(r=10^{-5}\), with median first flip 444.

![Matched Inkling latency](looped_report/figures/interim_inkling_base_latency.png)

**Figure 7.** Matched LOOP latency. The Base checkpoint's closed-loop feedback is less stable than the trained checkpoint's in this regime, even though both are evaluated with the same architecture, radius, and horizon.

![Prompt dependence](looped_report/figures/interim_prompt_heatmap.png)

**Figure 8.** Prompt dependence of the Ouro-1.4B temperature grid. Each panel is a fixed radius; rows are prompts and columns are temperatures. The same temperature can produce stable, partial, or saturated divergence depending on the prompt.

![Prompt consistency](looped_report/figures/interim_prompt_scatter.png)

**Figure 9.** Prompt-to-prompt consistency across the temperature grid. Departures from the diagonal show why a single-prompt intermediate fraction should not be treated as a model-wide constant.

## Interpretation

The saturated first report was a property of the chosen precision, radius, and temperature regime, not a universal lack of slow dynamics. FP32 removes the bfloat16 floor in Inkling, and temperature provides a second control axis in Ouro. The expanded data now contain delayed, partial, direction-resolved divergence that can be compared across loop counts and checkpoints.
"""
    md_path = REPO / "looped_report_slow_regimes.md"
    md_path.write_text(md, encoding="utf-8")
    subprocess.run(["python", str(REPO / "scripts" / "build_looped_pdf.py"), "--src", str(md_path),
                    "--out-dir", str(OUT), "--title", "Looped language models: slow regimes"], check=True)
    shutil.copy2(OUT / "looped_report_slow_regimes.pdf", OUT / "looped_report.pdf")
    for p in [OUT / "looped_report_slow_regimes.pdf", OUT / "looped_report_slow_regimes.html"]:
        if p.exists():
            p.unlink()
    print("updated", OUT / "looped_report.pdf")


if __name__ == "__main__":
    main()
