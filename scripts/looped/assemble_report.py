"""Assemble looped_report.md from the analysis outputs and copy report figures.

This is intentionally strict: it refuses to build a final report until all six
main runs, all six random controls, and the recurrence catalog are present.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "looped"
ANALYSIS = RUNS / "analysis"
FIG = RUNS / "figures"
RP = RUNS / "rp_suite"
TEMPLATE = Path(__file__).with_name("looped_report_template.md")
OUT_MD = REPO / "looped_report.md"
OUT_DIR = REPO / "looped_report"
OUT_FIG = OUT_DIR / "figures"

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32",
        "sensenova_bf16", "inkling_bf16", "inkling_base_bf16"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B",
    "ouro26_fp32": "Ouro-2.6B",
    "huginn_fp32": "Huginn-0125",
    "sensenova_bf16": "SenseNova-Loop-9B",
    "inkling_bf16": "Inkling-2-Mini",
    "inkling_base_bf16": "Inkling-2-Mini-Base",
}
MODES = ["ar", "tf", "loop", "replay", "crn"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(value, digits=2):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{x:.{digits}f}" if np.isfinite(x) else "-"


def fint(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(x):
        return "-"
    return str(int(x)) if x.is_integer() else f"{x:.1f}"


def extract_table(text, prefix):
    start = text.index(prefix)
    nxt = text.find("\n### Table ", start + len(prefix))
    return text[start:nxt if nxt >= 0 else len(text)].strip()


def getrow(rows, phase, tag, mode):
    return next((r for r in rows if r["phase"] == phase and r["tag"] == tag and r["mode"] == mode), None)


def win_list(rows, phase, mode):
    return [float(getrow(rows, phase, t, mode)["win_frac"]) for t in TAGS
            if getrow(rows, phase, t, mode) is not None]


def latency_list(rows, phase, mode):
    vals = []
    for t in TAGS:
        r = getrow(rows, phase, t, mode)
        if r is None:
            continue
        try:
            x = float(r["med_first"])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x):
            vals.append(x)
    return vals


def pct_list(vals):
    return ", ".join(f"{100*v:.0f}%" for v in vals)


def copy_fig(src, dst):
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copy2(src, dst)


def make_montage():
    """Four representative main-run RPs, selected by availability."""
    candidates = [
        (RP / "04_creative_comparisons/token_events/ouro14_fp32__p0__loop__read_events.png", "Ouro-1.4B LOOP: token events"),
        (RP / "01_reference_read/ouro14_fp32/ouro14_fp32__p0__loop__read_binary.png", "Ouro-1.4B LOOP: readout RP"),
        (RP / "04_creative_comparisons/token_events/inkling_bf16__p0__loop__read_events.png", "Inkling LOOP: token events"),
        (RP / "04_creative_comparisons/mode_pairs/ouro14_fp32__p0__loop_vs_replay__read_diff.png", "Ouro-1.4B LOOP vs REPLAY"),
        (RP / "04_creative_comparisons/token_events/huginn_fp32__p0__loop__read_events.png", "Huginn LOOP: token events"),
    ]
    chosen = [(p, label) for p, label in candidates if p.exists()][:4]
    if len(chosen) < 4:
        raise RuntimeError(f"Need four curated main-run RPs for montage, found {len(chosen)}")
    thumb_w, thumb_h = 1100, 700
    label_h = 42
    canvas = Image.new("RGB", (thumb_w * 2, (thumb_h + label_h) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(chosen):
        im = Image.open(path).convert("RGB")
        im = ImageOps.contain(im, (thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = (i % 2) * thumb_w
        y = (i // 2) * (thumb_h + label_h)
        canvas.paste(im, (x + (thumb_w - im.width) // 2, y + (thumb_h - im.height) // 2))
        draw.rectangle((x, y + thumb_h, x + thumb_w, y + thumb_h + label_h), fill="#f4f6f8")
        draw.text((x + 14, y + thumb_h + 11), label, fill="#111111")
    canvas.save(OUT_FIG / "fig21_rp_curated_examples.png", compress_level=3)


def main():
    rows = read_csv(ANALYSIS / "main_summary.csv")
    calib = read_csv(ANALYSIS / "calibration_runs.csv")
    fits = read_csv(ANALYSIS / "calibration_fits.csv")
    main_rows = [r for r in rows if r["phase"] == "main"]
    rand_rows = [r for r in rows if r["phase"] == "main_rand"]
    if len(main_rows) != 30 or len(rand_rows) != 30:
        raise RuntimeError(f"Incomplete main data: {len(main_rows)} main rows, {len(rand_rows)} random rows; need 30 each")
    for tag in TAGS:
        for mode in MODES:
            if getrow(rows, "main", tag, mode) is None or getrow(rows, "main_rand", tag, mode) is None:
                raise RuntimeError(f"Missing {tag} {mode}")
    catalog_path = RP / "06_catalog/rp_catalog.csv"
    counts_path = RP / "06_catalog/counts.json"
    if not catalog_path.exists() or not counts_path.exists():
        raise RuntimeError("Recurrence catalog missing; run generate_rp_suite.py first")
    catalog = read_csv(catalog_path)
    counts = json.loads(counts_path.read_text(encoding="utf-8"))
    total_png = sum(counts.values())
    curated = sum(v for k, v in counts.items() if k.startswith("05_remarkable_curated/"))
    n_rp_runs = len(set(r["run"] for r in catalog if r.get("kind") != "mode_pair"))
    table_text = (ANALYSIS / "report_tables.md").read_text(encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    figure_map = {
        "fig_calib_divergence_vs_r.png": "fig01_calibration_divergence.png",
        "fig_calib_dh0_vs_r.png": "fig02_initial_response.png",
        "fig_calib_latency_vs_r.png": "fig03_calibration_latency.png",
        "fig_calib_ar_collapse.png": "fig04_ar_collapse.png",
        "rsweep_divergence_vs_R.png": "fig05_rsweep_divergence.png",
        "rsweep_latency_vs_R.png": "fig06_rsweep_latency.png",
        "rsweep_pass_growth_vs_R.png": "fig07_rsweep_pass_growth.png",
        "main_mode_overview.png": "fig08_main_mode_overview.png",
        "main_flip_survival.png": "fig09_main_flip_survival.png",
        "main_dh_curves.png": "fig10_main_dh_curves.png",
        "main_flip_rasters.png": "fig11_main_flip_rasters.png",
        "main_pass_amplification.png": "fig12_main_pass_amplification.png",
        "main_layer_pass_heatmap_loop.png": "fig13_main_layer_pass_heatmap.png",
        "main_ref_pass_cosine.png": "fig14_main_ref_pass_cosine.png",
        "main_ref_token_collapse.png": "fig15_main_token_collapse.png",
        "main_rand_vs_trained.png": "fig16_main_rand_vs_trained.png",
        "rp_read_det_lam_by_mode.png": "fig17_rp_read_det_lam.png",
        "rp_mode_jaccard.png": "fig18_rp_mode_jaccard.png",
        "rp_layer_det_profiles.png": "fig19_rp_layer_det.png",
        "rp_pass_det_profiles.png": "fig20_rp_pass_det.png",
    }
    for src, dst in figure_map.items():
        copy_fig(FIG / src, OUT_FIG / dst)
    make_montage()

    ar_w = win_list(rows, "main", "ar")
    loop_w = win_list(rows, "main", "loop")
    ar_lat = latency_list(rows, "main", "ar")
    loop_lat = latency_list(rows, "main", "loop")
    controls_w = {m: win_list(rows, "main", m) for m in ("tf", "replay", "crn")}
    loop_summary = (f"LOOP is {loop_w[0]:.2f} in all six" if min(loop_w) == max(loop_w)
                    else f"LOOP ranges from {min(loop_w):.2f} to {max(loop_w):.2f}")
    summary = [
        f"- In the main $T=400$, $K=16$ runs, AR window-divergence ranges from {min(ar_w):.2f} to {max(ar_w):.2f} across the six checkpoints; {loop_summary}.",
        f"- Median first-flip latency spans {min(ar_lat):.0f}–{max(ar_lat):.0f} steps in AR and {min(loop_lat):.0f}–{max(loop_lat):.0f} steps in LOOP. These medians are over rows that flip and are not window-onset times.",
        "- The FP32 calibration shows a sharp AR threshold, while LOOP reaches 100% window divergence even at the smallest tested radii (Ouro-1.4B $r=0.003$, Ouro-2.6B $r=0.01$, Huginn $r=0.3$).",
        "- The bfloat16 models have a nonzero small-radius response. Inkling-Base already window-diverges in 87.5% of rows at $r=0$, so it is a negative control, not a calibrated model.",
        "- Inkling's $T=100$ calibration understates divergence: at $r=100$, the $T=300$, $K=16$ check gives AR window-divergence 1.00 with median first flip 94, versus 0.375 at $T=100$.",
        f"- The recurrence atlas contains {total_png:,} PNGs from {n_rp_runs} saved reference trajectories, including {curated} curated copies and a machine-readable catalog.",
    ]
    for m in ("tf", "replay", "crn"):
        summary.append(f"- {m.upper()} main window-divergence fractions are {pct_list(controls_w[m])}; isolated flips are not treated as sustained divergence.")

    main_findings = ["**Per-model reading of Table 4a.**"]
    for tag in TAGS:
        ar = getrow(rows, "main", tag, "ar")
        lp = getrow(rows, "main", tag, "loop")
        vals = ", ".join(f"{m.upper()} {fnum(getrow(rows, 'main', tag, m)['win_frac'])}" for m in MODES)
        main_findings.append(
            f"- **{PRETTY[tag]}:** AR window-divergence {fnum(ar['win_frac'])} with median first flip {fint(ar['med_first'])}; "
            f"LOOP {fnum(lp['win_frac'])} with median first flip {fint(lp['med_first'])}. All five window fractions: {vals}.")
    main_findings.append("")
    base_ar = getrow(rows, "main", "inkling_base_bf16", "ar")
    if base_ar is not None and float(base_ar["win_frac"]) >= 0.8:
        main_findings.append(
            f"The Base checkpoint's main AR run has window divergence {fnum(base_ar['win_frac'])} and median first flip "
            f"{fint(base_ar['med_first'])}, consistent with the floor observed in its $r=0$ calibration. Its main results are reported for completeness, not as evidence for a calibrated divergence threshold.")
        main_findings.append("")
    n_control_cells = sum(len(controls_w[m]) for m in controls_w)
    n_control_nonzero = sum(sum(v > 1e-9 for v in controls_w[m]) for m in controls_w)
    main_findings.append(
        f"TF, REPLAY, and CRN produce sustained token divergence in {n_control_nonzero} of {n_control_cells} trained model/mode cells. "
        "This is a stronger statement than saying that perturbations always decay: hidden states can separate substantially while the greedy token stream fails the sustained-window criterion.")
    calibrated_tags = TAGS[:-1]  # Base is a floor-dominated negative control.
    for m, label in (("tf", "Teacher forcing"), ("replay", "The REPLAY control"), ("crn", "The CRN control")):
        cvals = [float(getrow(rows, "main", t, m)["win_frac"]) for t in calibrated_tags]
        if all(v == 0.0 for v in cvals):
            avals = [float(getrow(rows, "main", t, m)["any_frac"]) for t in calibrated_tags]
            main_findings.append(
                f"{label} has zero window divergence in all five calibrated trained checkpoints, even though any-flip fractions are "
                f"{pct_list(avals)}. Within this protocol, sustained token divergence requires the corresponding "
                "own-token or closed-loop feedback rather than merely a propagated hidden-state difference.")
            main_findings.append("")
    zero_window_controls = []
    for tag in TAGS:
        for m in ("tf", "replay", "crn"):
            r = getrow(rows, "main", tag, m)
            if r is not None and float(r["win_frac"]) == 0.0:
                zero_window_controls.append((float(r["dh_tend"]), tag, m))
    if zero_window_controls:
        dmax, tmax, mmax = max(zero_window_controls)
        main_findings.append(
            f"The largest final readout distance among zero-window control cells is {dmax:.2f} in {PRETTY[tmax]} {mmax.upper()}. "
            "That case is a useful reminder that token-level window divergence and hidden-state separation are different measurements.")
    g0 = [float(getrow(rows, "main", t, "loop")["pass_growth_geom_t0"]) for t in TAGS]
    ge = [float(getrow(rows, "main", t, "loop")["pass_growth_geom_tend"]) for t in TAGS]
    cos = [float(getrow(rows, "main", t, "loop")["href_cos_firstlast"]) for t in TAGS]
    main_findings.append(
        f"In LOOP mode, the geometric-mean within-token pass growth at $t=0$ ranges from {min(g0):.2f} to {max(g0):.2f}; "
        f"at the final token it ranges from {min(ge):.2f} to {max(ge):.2f}. The first-to-last reference pass cosine ranges from "
        f"{min(cos):.2f} to {max(cos):.2f}. These are separate measurements: perturbation amplification compares rows, "
        "whereas pass cosine describes rotation of the unperturbed reference state.")
    tmax = TAGS[int(np.argmax(g0))]
    tmin = TAGS[int(np.argmin(g0))]
    main_findings.append(
        f"The largest first-token LOOP pass growth is in {PRETTY[tmax]} ({max(g0):.2f}) and the smallest is in "
        f"{PRETTY[tmin]} ({min(g0):.2f}). Strong within-token amplification is therefore not necessary for "
        "closed-loop token divergence across these checkpoints.")

    random_findings = []
    for tag in TAGS:
        parts = []
        for m in ("ar", "loop"):
            tr = getrow(rows, "main", tag, m)
            rd = getrow(rows, "main_rand", tag, m)
            parts.append(f"{m.upper()} {fnum(tr['win_frac_250'])}/{fnum(rd['win_frac_250'])}")
        random_findings.append(f"- **{PRETTY[tag]}:** trained/random window fractions on the first 250 steps are " + ", ".join(parts) + ".")
    higher = []
    for tag in TAGS:
        for m in MODES:
            tr = float(getrow(rows, "main", tag, m)["win_frac_250"])
            rd = float(getrow(rows, "main_rand", tag, m)["win_frac_250"])
            if rd > tr + 1e-9:
                higher.append(f"{PRETTY[tag]} {m.upper()}")
    random_findings.append("")
    random_findings.append(
        "Random initialization has higher matched-horizon window divergence in " + (", ".join(higher) if higher else "no model/mode cell") +
        ". This comparison is descriptive: random weights change the output distribution and internal dynamics together, so a higher or lower fraction is not attributed to a single training effect.")
    ouro_cautions = []
    for tag in ("ouro14_fp32", "ouro26_fp32"):
        rd = getrow(rows, "main_rand", tag, "ar")
        if rd is not None:
            ouro_cautions.append(f"{PRETTY[tag]} $dh(0)={fnum(rd['dh_t0'])}$ and median first flip {fint(rd['med_first'])}")
    if ouro_cautions:
        random_findings.append(
            "The Ouro random controls start near the imposed perturbation scale (" + "; ".join(ouro_cautions) +
            "), so their saturated fractions should not be read as a like-for-like measure of trained-model stability.")

    # RP aggregates, main phase only.
    read = {}
    for r in catalog:
        if r.get("phase") == "main" and r.get("kind") == "read":
            read[(r["tag"], r["mode"])] = r
    det_ar = [float(read[(t, "ar")]["rqa_det"]) for t in TAGS if (t, "ar") in read]
    det_loop = [float(read[(t, "loop")]["rqa_det"]) for t in TAGS if (t, "loop") in read]
    pair = next((r for r in catalog if r.get("phase") == "main" and r.get("tag") == "ouro14_fp32"
                 and r.get("mode") == "loop_vs_replay" and r.get("kind") == "mode_pair"), None)
    rp_sentence = (
        f"Main readout DET ranges from {min(det_ar):.2f} to {max(det_ar):.2f} in AR and from {min(det_loop):.2f} to {max(det_loop):.2f} in LOOP. "
        "These ranges are not a ranking of models: the trajectories have different token streams and each RP uses its own distance threshold. ")
    if pair:
        rp_sentence += (f"For Ouro-1.4B, the LOOP-versus-REPLAY readout Jaccard is {fnum(pair['jaccard'])} and CRP diagonal synchronization is "
                        f"{fnum(pair['crp_sync'])}; this compares recurrence structure, not raw hidden-state equality. ")
    rp_sentence += "The catalog also includes threshold-sensitivity and Euclidean-contrast plots so that the RR = 0.03 view can be checked against nearby choices."

    values = {
        "{{GENERATED_UTC}}": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "{{SUMMARY_BULLETS}}": "\n".join(summary),
        "{{MAIN_FINDINGS}}": "\n".join(main_findings),
        "{{RANDOM_FINDINGS}}": "\n".join(random_findings),
        "{{RP_FINDINGS}}": rp_sentence,
        "{{COUNTS}}": (f"The delivered atlas contains **{total_png:,} PNGs**, **{len(catalog):,} catalog rows**, "
                       f"and **{n_rp_runs} saved reference trajectories**; **{curated} PNGs** are copied into the curated folder. "
                       f"The analysis CSV contains {len(rows)} main/random/$R$-sweep rows and {len(calib)} calibration rows."),
        "{{TABLE1}}": extract_table(table_text, "### Table 1."),
        "{{TABLE2}}": extract_table(table_text, "### Table 2."),
        "{{TABLE3A}}": extract_table(table_text, "### Table 3a."),
        "{{TABLE3B}}": extract_table(table_text, "### Table 3b."),
        "{{TABLE4A}}": extract_table(table_text, "### Table 4a."),
        "{{TABLE4B}}": extract_table(table_text, "### Table 4b."),
        "{{TABLE5}}": extract_table(table_text, "### Table 5."),
        "{{TABLE6}}": extract_table(table_text, "### Table 6."),
    }
    text = TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace(key, value)
    leftover = sorted(set(re.findall(r"\{\{[A-Z0-9_]+\}\}", text)))
    if leftover:
        raise RuntimeError(f"Unreplaced placeholders: {leftover}")
    OUT_MD.write_text(text.replace("](figures/", "](looped_report/figures/"), encoding="utf-8")
    (OUT_DIR / "looped_report.md").write_text(text, encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(text):,} characters)")
    print(f"Copied {len(figure_map) + 1} figures to {OUT_FIG}")


if __name__ == "__main__":
    main()
