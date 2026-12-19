"""Build the interim temperature-regime PDF update from x11 Ouro-1.4B runs."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "results" / "looped_expanded"
OUT = REPO / "looped_report"
OUT_FIG = OUT / "figures"


def med(vals):
    a = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    return float(np.median(a)) if a else float("nan")


def main():
    import sys
    sys.path.insert(0, str(HERE))
    import expanded_analysis as ea
    rows = []
    for p in sorted(glob.glob(str(ROOT / "ouro14_fp32/p0/temp_sweep/T*/r*/loop/softloop.npz"))):
        parts = p.replace("\\", "/").split("/")
        temp = float(parts[-4][1:]); r = float(parts[-3][1:])
        rows.append(ea.analyze(p, "temp", "ouro14_fp32", "loop", r, 4, 0))
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plt = ea.setup_mpl()
    temps = sorted(set(r["temp"] for r in rows)); radii = sorted(set(r["r"] for r in rows))

    for quantity, ylabel, name in [
        ("win_T400", "window-diverged fraction at T=400", "temp_win"),
        ("med_first", "median first top-1 flip", "temp_first"),
        ("med_window_end", "median step completing 25-in-50 window", "temp_window"),
        ("pass_growth_t0", "geometric-mean pass growth at t=0", "temp_pass"),
    ]:
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        for r in radii:
            vals = [med([x[quantity] for x in rows if x["temp"] == t and x["r"] == r]) for t in temps]
            ax.plot(temps, vals, marker="o", ms=4, lw=1.6, label=f"r={r:g}")
        ax.set_xscale("log"); ax.set_xlabel("LOOP feedback temperature")
        ax.set_ylabel(ylabel); ax.legend(frameon=False, ncol=3, fontsize=8)
        if quantity == "win_T400":
            ax.set_ylim(-.03, 1.03)
        else:
            ax.set_yscale("symlog", linthresh=10)
        ax.set_title("Ouro-1.4B — temperature changes the divergence regime")
        ea.save(fig, OUT_FIG / f"interim_{name}.png")

    # Hidden-state curves at r=0.1 for representative temperatures.
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, temp in zip(axes, [0.05, 0.1, 0.25, 1.0]):
        p = ROOT / "ouro14_fp32/p0/temp_sweep" / f"T{temp:g}" / "r0.1/loop/softloop.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        dh = np.median(z["dh_read"].astype(float), axis=0)
        ax.plot(np.arange(1, len(dh) + 1), dh, color="#2ca02c", lw=1.6)
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
        ax.set_xlabel("step"); ax.set_ylabel("median dh(t)"); ax.set_title(f"T={temp:g}, r=0.1")
    fig.suptitle("Hidden-state response at fixed radius across feedback temperature", y=1.02)
    ea.save(fig, OUT_FIG / "interim_temp_dh.png")

    md = """# Looped language models: temperature creates slow, non-saturated regimes

This PDF update uses the new x11 Ouro-1.4B feedback-temperature sweep. Radius alone often pushed LOOP directly into saturation; lowering the soft-embedding temperature produces measurable delayed and partial token divergence.

![Temperature and window divergence](looped_report/figures/interim_temp_win.png)

**Figure 1.** Window-diverged fraction at \(T=400\) versus feedback temperature. Each curve is a fixed prompt-embedding radius. The interesting region is the transition, not the saturated endpoints.

![Temperature and first flip](looped_report/figures/interim_temp_first.png)

**Figure 2.** Median first top-1 flip versus temperature. Low temperature delays the first token change; at \(T=0.25\), \(r=0.01\), the median first flip is 231 steps.

![Temperature and sustained divergence](looped_report/figures/interim_temp_window.png)

**Figure 3.** Median step completing a 25-in-50 window. At \(T=0.25\), \(r=0.01\), half of the directions reach sustained divergence, with median completion at step 255. At \(T=0.05\), \(r=0.1\), the fraction is 62.5% and median first flip is 232.5 steps.

![Temperature and pass growth](looped_report/figures/interim_temp_pass.png)

**Figure 4.** Within-token pass growth at \(t=0\). Temperature changes the closed-loop embedding geometry, but the token-level transition is not a simple proxy for first-token pass amplification.

![Temperature and hidden-state curves](looped_report/figures/interim_temp_dh.png)

**Figure 5.** Hidden-state distance at fixed \(r=0.1\) for four temperatures. The curves show that slower token divergence is still accompanied by substantial hidden-state growth.

## Why this matters

The original saturated LOOP curves were not evidence that every radius must diverge instantly. They were evidence that temperature 1.0 and the selected radii often lie in the saturated regime. The temperature sweep provides a second control axis and yields the slower, partial, direction-resolved divergence needed for meaningful dynamical comparison. The next update will add the same analysis for Ouro-2.6B and the remaining models.
"""
    md_path = REPO / "looped_report_temperature.md"
    md_path.write_text(md, encoding="utf-8")
    subprocess.run(["python", str(REPO / "scripts" / "build_looped_pdf.py"), "--src", str(md_path),
                    "--out-dir", str(OUT), "--title", "Looped language models: temperature regimes"], check=True)
    shutil.copy2(OUT / "looped_report_temperature.pdf", OUT / "looped_report.pdf")
    for p in [OUT / "looped_report_temperature.pdf", OUT / "looped_report_temperature.html"]:
        if p.exists():
            p.unlink()
    print("updated", OUT / "looped_report.pdf")


if __name__ == "__main__":
    main()
