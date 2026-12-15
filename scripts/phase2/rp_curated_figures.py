#!/usr/bin/env python3
"""Build the curated phase-2 recurrence-plot collection.

Every panel is recomputed from the cached hidden states (float16 copies of the
exact replay states) with the campaign RP settings: cosine distance, RR = 0.05
quantile, Theiler = 1.  Rendering follows the simplified paper style: square
black-on-white panels, ticks only at 1 and N, no metric subtitles.

Run on x11:
    python3 ~/LLM/make_phase2_curated.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.expanduser("~/LLM")
REPO = os.path.join(ROOT, "chaos_llm_2026")
CACHE = os.path.join(ROOT, "rp_phase2_cache")
OUT = os.path.join(ROOT, "rp_phase2_curated_2026-12-15")
FIGDIR = os.path.join(OUT, "figures")
sys.path.insert(0, os.path.join(REPO, "src"))
from chaos_llm.rp.metrics import pairwise_distance, threshold_matrix  # noqa: E402

RR = 0.05
THEILER = 1
MAX_RENDER_DIM = 1000
FS_TITLE = 10.4
FS_PANEL = 9.6

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#111111",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

MODEL_NAMES = {
    "pythia": "Pythia-410M",
    "qwen25": "Qwen2.5-3B",
    "qwen34": "Qwen3-4B",
    "qwen35": "Qwen3.5-2B",
    "ds15": "DeepSeek-1.5B",
    "phi": "Phi-4-mini",
    "mamba": "Mamba-130M",
    "randqwen": "randQwen",
    "qwen314": "Qwen3-14B",
    "qwen35_9b": "Qwen3.5-9B",
    "ds14": "DeepSeek-14B",
    "phi4": "Phi-4",
}
PROMPT_NAMES = {
    "p1": "interstellar_travel",
    "p2": "ocean_currents",
    "p3": "history_of_computing",
    "p4": "urban_transportation",
}


def cache_path(run):
    return os.path.join(CACHE, run + ".npz")


def load_layer(run, layer):
    with np.load(cache_path(run)) as z:
        return z["h_first" if layer == "first" else "h_last"].astype(np.float32)


def make_rp(X, theiler=THEILER):
    D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
    R, _ = threshold_matrix(D, target_rr=RR, method="quantile", theiler=theiler)
    return R


def make_cross_rp(X, Y):
    D = pairwise_distance(X, Y, metric="cosine", compute_dtype=np.float32)
    R, _ = threshold_matrix(D, target_rr=RR, method="quantile", theiler=0)
    return R


def downsample_or(R, max_dim=MAX_RENDER_DIM):
    n, m = R.shape
    if n <= max_dim and m <= max_dim:
        return np.asarray(R, dtype=bool)
    s = int(np.ceil(max(n, m) / max_dim))
    h, w = (n // s) * s, (m // s) * s
    return np.any(
        np.asarray(R, dtype=bool)[:h, :w].reshape(n // s, s, m // s, s), axis=(1, 3)
    )


def style_axes(ax, n, m, title=None, xlabel="Step $j$", ylabel="Step $i$"):
    ax.set_xlim(0.5, m + 0.5)
    ax.set_ylim(0.5, n + 0.5)
    ax.set_xticks([1, m])
    ax.set_yticks([1, n])
    ax.set_xticklabels(["1", str(m)])
    ax.set_yticklabels(["1", str(n)])
    ax.tick_params(labelsize=9.7, width=0.6, length=3.0, pad=2.5)
    ax.set_xlabel(xlabel, fontsize=10.6, labelpad=3)
    ax.set_ylabel(ylabel, fontsize=10.6, labelpad=3)
    if title:
        ax.set_title(title, fontsize=FS_PANEL, pad=4)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def draw_rp(ax, R, title=None, **kw):
    n, m = R.shape
    disp = downsample_or(R)
    ax.imshow(
        disp.astype(np.uint8),
        cmap="binary",
        vmin=0,
        vmax=1,
        origin="lower",
        aspect="equal",
        extent=(0.5, m + 0.5, 0.5, n + 0.5),
        interpolation="nearest",
        resample=False,
    )
    style_axes(ax, n, m, title, **kw)


def single_fig():
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.135, top=0.905)
    return fig, ax


def multi_fig(n_panels):
    width = {2: 7.2, 3: 10.6}[n_panels]
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(width, 3.75),
        gridspec_kw={"wspace": 0.26},
    )
    fig.subplots_adjust(left=0.058, right=0.995, bottom=0.135, top=0.865)
    return fig, axes


# --------------------------------------------------------------------------- #
# Figure definitions
# --------------------------------------------------------------------------- #
SINGLES = [
    dict(num="01", slug="pythia_butterfly", run="pythia__p2__T1.0__loop", layer="last",
         note="Fan-shaped recurrence region opening out of a drifting diagonal band."),
    dict(num="02", slug="pythia_frozen_staircase", run="pythia__p1__T2.0__loop", layer="first",
         note="Staircase of short-lived regimes ending in a large frozen block."),
    dict(num="03", slug="qwen25_regime_block", run="qwen25__p2__T1.0__loop", layer="first",
         note="Abrupt switch from a curved transient into one densely recurrent regime."),
    dict(num="04", slug="qwen34_nested_blocks", run="qwen34__p1__T2.0__loop", layer="first",
         note="Nested recurrent blocks along the diagonal (returns at several timescales)."),
    dict(num="05", slug="qwen314_jagged_chain", run="qwen314__p2__T1.0__loop", layer="first",
         note="Jagged chain of recurring clusters with long return times."),
    dict(num="06", slug="ds15_long_period_bands", run="ds15__p1__T2.0__loop", layer="first",
         note="Long-period recurrence bands with an envelope of shorter returns."),
    dict(num="07", slug="pythia_layered_staircase", run="pythia__p3__T1.0__loop", layer="last",
         note="Layered staircase: recurrence blocks detach from the diagonal as the orbit drifts."),
    dict(num="08", slug="phi_shattered_blocks", run="phi__p3__T1.0__loop", layer="first",
         note="Shattered recurrence blocks with strong off-diagonal structure."),
]

COMPARISONS = [
    dict(
        num="09", slug="qwen35_9b_first_vs_last", kind="first_last",
        title="Qwen3.5-9B — closed loop",
        panels=[
            dict(label="first layer", run="qwen35_9b__p3__T1.0__loop", layer="first"),
            dict(label="last layer", run="qwen35_9b__p3__T1.0__loop", layer="last"),
        ],
        note="Same orbit: smooth diagonal band in the first block, checkerboard lattice in the last.",
    ),
    dict(
        num="10", slug="pythia_temperature", kind="temperature",
        title="Pythia-410M — closed loop",
        panels=[
            dict(label="T = 0.35", run="pythia__p1__T0.35__loop", layer="first"),
            dict(label="T = 2.0", run="pythia__p1__T2.0__loop", layer="first"),
        ],
        note="Low temperature: fine quasi-periodic lattice. High temperature: staircase into a frozen block.",
    ),
    dict(
        num="11", slug="mamba_vs_pythia", kind="models",
        title=None,
        panels=[
            dict(label="Mamba-130M — closed loop", run="mamba__p2__T1.0__loop", layer="last"),
            dict(label="Pythia-410M — closed loop", run="pythia__p2__T1.0__loop", layer="last"),
        ],
        note="Same prompt and protocol: straight recurrent band (Mamba) vs fan (Pythia).",
    ),
    dict(
        num="12", slug="qwen25_feedback_modes", kind="feedback",
        title="Qwen2.5-3B — feedback mode",
        panels=[
            dict(label="closed loop", run="qwen25__p2__T1.0__loop", layer="last"),
            dict(label="greedy decoding", run="qwen25__p2__T0__argmax", layer="last"),
            dict(label="cross-recurrence", run=None, layer="last"),
        ],
        note="Soft feedback keeps a wandering orbit; greedy decoding collapses into a repeated state. "
             "Cross-RP: rows closed loop, columns greedy.",
    ),
    dict(
        num="13", slug="randqwen_control", kind="control",
        title="randQwen — random weights",
        panels=[
            dict(label="closed loop", run="randqwen__p1__T2.0__loop", layer="last"),
            dict(label="CRN sampling", run="randqwen__p1__T1.0__crn", layer="last"),
        ],
        note="Random-weight control: a single rigid band in the closed loop, an unstructured cloud under sampling.",
    ),
]


# --------------------------------------------------------------------------- #
# Metrics side table (from the float32 scan)
# --------------------------------------------------------------------------- #
def load_metrics():
    out = {}
    for host in ("x11", "spark"):
        path = os.path.join(CACHE, f"scan_metrics_{host}.csv")
        if not os.path.isfile(path):
            continue
        for row in csv.DictReader(open(path, encoding="utf-8")):
            key = (row["model"], row["prompt"], row["temp"], row["mode"])
            out[key] = row
    return out


def metrics_for(run, layer, metrics):
    model, prompt, temp, mode = run.split("__")
    temp = temp[1:]
    row = metrics.get((model, prompt, temp, mode))
    if row is None:
        return None
    m = json.loads(row["first" if layer == "first" else "last"])
    return dict(
        host=row["host"],
        det=m["det"], lam=m["lam"], tt=m["tt"],
        source=row["source"],
    )


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    metrics = load_metrics()
    manifest = []
    pdf_path = os.path.join(OUT, "all_figures.pdf")
    pdf = PdfPages(pdf_path)

    def save(fig, num, slug, ax_ref):
        base = os.path.join(FIGDIR, f"{num}_{slug}")
        # Pin every panel to the same pixel width so the binary RP rasterises
        # identically in singles and comparison figures.
        fig.canvas.draw()
        w_in = ax_ref.get_window_extent().width / fig.dpi
        png_dpi = 620.0 / max(w_in, 0.1)
        fig.savefig(base + ".pdf", format="pdf", bbox_inches="tight", dpi=600)
        fig.savefig(base + ".png", format="png", bbox_inches="tight", dpi=png_dpi)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        print("wrote", base, f"(png {png_dpi:.0f} dpi)")

    def add_row(fig_name, panel_label, model, prompt, temp, mode, layer, run, note):
        info = metrics_for(run, layer, metrics)
        manifest.append(
            dict(
                figure=fig_name,
                panel=panel_label,
                model=MODEL_NAMES.get(model, model),
                prompt=PROMPT_NAMES.get(prompt, prompt),
                temp=temp,
                mode=mode,
                layer=layer,
                n=1600,
                rr=RR,
                theiler=THEILER,
                host=(info or {}).get("host", ""),
                source_run=(info or {}).get("source", ""),
                det=round((info or {}).get("det", float("nan")), 4),
                lam=round((info or {}).get("lam", float("nan")), 4),
                tt=round((info or {}).get("tt", float("nan")), 4),
                run_id=run,
                note=note,
            )
        )

    # ---- singles
    for spec in SINGLES:
        run, layer = spec["run"], spec["layer"]
        model, prompt, temp, mode = run.split("__")
        temp = temp[1:]
        R = make_rp(load_layer(run, layer))
        fig, ax = single_fig()
        title = f"{MODEL_NAMES.get(model, model)} — closed loop"
        draw_rp(ax, R, None)
        ax.set_title(title, fontsize=FS_TITLE, pad=7)
        fig_name = f"{spec['num']}_{spec['slug']}"
        save(fig, spec["num"], spec["slug"], ax)
        add_row(
            fig_name, "single", model, prompt, temp,
            "closed loop" if mode == "loop" else mode, layer, run, spec["note"],
        )

    # ---- comparisons
    for spec in COMPARISONS:
        n_panels = len(spec["panels"])
        fig, axes = multi_fig(n_panels)
        fig_name = f"{spec['num']}_{spec['slug']}"
        if spec["title"]:
            fig.suptitle(spec["title"], fontsize=11.2, y=0.975)

        if spec["kind"] == "feedback":
            run_loop = spec["panels"][0]["run"]
            run_ar = spec["panels"][1]["run"]
            Rl = make_rp(load_layer(run_loop, "last"))
            Ra = make_rp(load_layer(run_ar, "last"))
            Rc = make_cross_rp(load_layer(run_loop, "last"), load_layer(run_ar, "last"))
            draw_rp(axes[0], Rl, spec["panels"][0]["label"])
            draw_rp(axes[1], Ra, spec["panels"][1]["label"])
            draw_rp(
                axes[2], Rc, spec["panels"][2]["label"],
                xlabel="Step $j$ (greedy)", ylabel="Step $i$ (loop)",
            )
        else:
            for ax, panel in zip(axes, spec["panels"]):
                R = make_rp(load_layer(panel["run"], panel["layer"]))
                draw_rp(ax, R, panel["label"])

        save(fig, spec["num"], spec["slug"], axes[0])
        for panel in spec["panels"]:
            if panel["run"] is None:
                continue
            run = panel["run"]
            model, prompt, temp, mode = run.split("__")
            temp = temp[1:]
            mode_disp = {
                "loop": "closed loop",
                "argmax": "greedy decoding",
                "crn": "CRN sampling",
            }.get(mode, mode)
            add_row(
                fig_name, panel["label"], model, prompt, temp, mode_disp,
                panel["layer"], run, spec["note"],
            )

    pdf.close()

    # ---- manifest
    man_path = os.path.join(OUT, "manifest.csv")
    fields = list(manifest[0].keys())
    with open(man_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest)
    print("wrote", man_path, len(manifest), "rows")

    # ---- contact sheets (separate: the comparison figures are wide)
    from PIL import Image, ImageDraw

    def sheet(names, cols, cell_w, cell_h, out_name, label):
        rows = (len(names) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + 26)), "white")
        d = ImageDraw.Draw(sheet)
        for i, png in enumerate(names):
            im = Image.open(png).convert("RGB")
            im.thumbnail((cell_w - 16, cell_h - 16), Image.LANCZOS)
            x = (i % cols) * cell_w + (cell_w - im.width) // 2
            y = (i // cols) * (cell_h + 26) + 6
            sheet.paste(im, (x, y))
            d.text(((i % cols) * cell_w + 8, y + cell_h - 12),
                   os.path.splitext(os.path.basename(png))[0], fill="black")
        path = os.path.join(OUT, out_name)
        sheet.save(path)
        print("wrote", path, sheet.size)

    singles_pngs = [
        os.path.join(FIGDIR, f"{s_['num']}_{s_['slug']}.png") for s_ in SINGLES
    ]
    comp_pngs = [
        os.path.join(FIGDIR, f"{c_['num']}_{c_['slug']}.png") for c_ in COMPARISONS
    ]
    sheet(singles_pngs, 4, 560, 560, "contact_singles.png", "singles")
    sheet(comp_pngs, 2, 980, 520, "contact_comparisons.png", "comparisons")


if __name__ == "__main__":
    main()
