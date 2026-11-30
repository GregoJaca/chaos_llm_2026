"""Re-export any cataloged Correlation Dimension plot directly to vector PDF from saved curve data."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def export_record_to_pdf(rec: dict, out_pdf: str, suite_root: str) -> None:
    data_dir = os.path.join(suite_root, "06_data_for_pdf")
    pid = rec["plot_id"]
    arr = None
    for cname in ("d2_curves_cache.npz", "d2_curves_cache_x11.npz"):
        cp = os.path.join(data_dir, cname)
        if os.path.exists(cp):
            with np.load(cp) as z:
                if pid in z:
                    arr = z[pid]
                    break
    if arr is None:
        raise FileNotFoundError(f"Curve cache entry not found for plot_id={pid}")

    eps_rel, c0, cp, sp = arr[0], arr[1], arr[2], arr[3]
    d_typ = float(rec["d_typ"])
    fig = Figure(figsize=(8.4, 3.6), facecolor="white")
    FigureCanvasPdf(fig)
    axs = fig.subplots(1, 2)

    ok0 = c0 > 0
    okp = cp > 0
    if np.any(ok0):
        axs[0].loglog(eps_rel[ok0], c0[ok0], "--", color="#9ca3af", lw=1.0, label="W=0")
    if np.any(okp):
        axs[0].loglog(eps_rel[okp], cp[okp], "-", color="#1d4ed8", lw=1.7, label=f"W={int(rec['primary_theiler'])}")

    d2 = float(rec["d2"])
    ic = float(rec["intercept"])
    elo, ehi = float(rec["eps_lo"]), float(rec["eps_hi"])
    if np.isfinite(d2) and np.isfinite(elo) and ehi > elo:
        axs[0].axvspan(elo / d_typ, ehi / d_typ, color="#dbeafe", alpha=0.55)
        e_seg = np.geomspace(elo, ehi, 20)
        axs[0].loglog(e_seg / d_typ, 10.0 ** (d2 * np.log10(e_seg) + ic), "-", color="#dc2626", lw=2.0, label=f"Fit D2={d2:.2f}")

    axs[0].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$")
    axs[0].set_ylabel(r"$C(\varepsilon)$")
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].grid(True, which="both", alpha=0.22)
    axs[0].legend(fontsize=7.5, loc="lower right")

    fin = np.isfinite(sp)
    if np.any(fin):
        axs[1].semilogx(eps_rel[fin], sp[fin], "-", color="#1d4ed8", lw=1.5, label="Local slope")
    if np.isfinite(d2):
        axs[1].axhline(d2, color="#dc2626", ls="--", lw=1.3, label=f"D2={d2:.2f}")
    axs[1].axhline(float(rec["er_bound"]), color="#7c3aed", ls=":", lw=1.1, label="ER bound")
    axs[1].set_ylim(0, max(10.0, d2 * 1.3 if np.isfinite(d2) else 12.0))
    axs[1].set_xlabel(r"$\varepsilon / d_{\mathrm{typ}}$")
    axs[1].set_ylabel(r"Local Slope $d\log C / d\log\varepsilon$")
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    axs[1].grid(True, which="both", alpha=0.22)
    axs[1].legend(fontsize=7.5, loc="upper left")

    fig.suptitle(f"{rec['model']} | {rec['mode']} | {rec['prompt']} | {rec['layer']} | N={rec['N']} | D2={d2:.2f}", fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-id", required=True)
    ap.add_argument("--out-pdf", required=True)
    ap.add_argument("--suite-root", default=os.path.join(REPO_ROOT, "results", "d2_suite"))
    args = ap.parse_args()
    cat = json.load(open(os.path.join(args.suite_root, "06_data_for_pdf", "d2_catalog.json"), encoding="utf-8"))
    matches = [r for r in cat["records"] if r["plot_id"] == args.plot_id]
    if not matches:
        raise KeyError(f"plot_id not found: {args.plot_id}")
    export_record_to_pdf(matches[0], args.out_pdf, args.suite_root)
    print(f"Exported vector PDF -> {args.out_pdf}")


if __name__ == "__main__":
    main()
