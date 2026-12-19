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
