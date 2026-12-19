"""Assemble the figure-first expanded report from expanded_summary.csv."""
from __future__ import annotations

import csv
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "results" / "looped_expanded"
ANALYSIS = ROOT / "analysis"
FIG = ROOT / "figures"
TEMPLATE = HERE / "expanded_report_template.md"
OUT_MD = REPO / "looped_report_v2.md"
OUT_DIR = REPO / "looped_report_v2"
OUT_FIG = OUT_DIR / "figures"

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32", "sensenova_fp32",
        "inkling_fp32", "inkling_base_fp32"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125",
    "sensenova_fp32": "SenseNova-Loop-9B", "inkling_fp32": "Inkling-2-Mini",
    "inkling_base_fp32": "Inkling-2-Mini-Base",
}
FIGURES = [
    "exp_fine_ar_horizon.png", "exp_fine_loop_horizon.png", "exp_fine_zero_floor.png", "exp_fine_effective_radius.png", "exp_fine_dh0_plateaus.png", "exp_fine_loop_latency.png",
    "exp_fine_window_ecdf.png", "exp_fine_firstflip_ecdf.png", "exp_fine_selected_dh.png", "exp_fine_selected_dh_normalized.png",
    "exp_fine_hidden_vs_token.png", "exp_fine_growth_timescales.png", "exp_fine_pass_growth.png", "exp_rR_phase_maps.png", "exp_rR_pass_growth.png",
    "exp_rR_lines.png", "exp_rR_exit.png", "exp_rp_ouro_loop_R.png", "exp_pca_ouro_ar_loop.png",
    "exp_match_win_phase.png", "exp_match_latency_phase.png", "exp_match_trained_base_win.png",
    "exp_match_prompt_consistency.png", "exp_match_pass_growth.png", "exp_match_layer_pass.png",
    "exp_match_token_rqa.png", "exp_rp_inkling_trained_base.png", "exp_pca_inkling_trained_base.png",
    "exp_mp_ar_prompts.png", "exp_mp_loop_prompts.png", "exp_temp_win.png", "exp_temp_latency.png",
    "exp_temp_window_latency.png", "exp_temp_pass_growth.png",
]


def f(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return f"{v:.{nd}f}" if np.isfinite(v) else "-"


def med(vals):
    a = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    return float(np.median(a)) if a else float("nan")


def main():
    rows = list(csv.DictReader(open(ANALYSIS / "expanded_summary.csv", encoding="utf-8")))
    fine = [r for r in rows if r["phase"] in ("fine", "ultrafine")]
    match = [r for r in rows if r["phase"] == "match"]
    mp = [r for r in rows if r["phase"] == "mp"]
    OUT_DIR.mkdir(parents=True, exist_ok=True); OUT_FIG.mkdir(parents=True, exist_ok=True)
    missing = [x for x in FIGURES if not (FIG / x).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expanded figures: {missing}")
    for name in FIGURES:
        shutil.copy2(FIG / name, OUT_FIG / name)
    shutil.copy2(REPO / "looped_expanded_methods.md", OUT_DIR / "looped_expanded_methods.md")

    selected = {}
    table = ["| Model | selected r | LOOP win T=800 | LOOP median first flip | LOOP median window completion | AR win T=800 | same-response radii | floor flag |",
             "|---|---|---|---|---|---|---|---|"]
    for tag in TAGS:
        cand = [r for r in fine if r["tag"] == tag and r["mode"] == "loop" and float(r["r"]) > 0]
        if not cand:
            continue
        clean = [r for r in cand if not int(r.get("floor_flag", 0) or 0)]
        unique = [r for r in clean if sum(1 for x in fine if x["tag"] == tag and x["mode"] == "loop" and x["response_sig"] == r["response_sig"]) == 1]
        r = min(unique or clean or cand, key=lambda x: abs(float(x["win_T800"]) - .5))
        selected[tag] = r
        ar = [x for x in fine if x["tag"] == tag and x["mode"] == "ar" and x["r"] == r["r"]]
        plateau = sum(1 for x in fine if x["tag"] == tag and x["mode"] == "loop" and x["response_sig"] == r["response_sig"])
        table.append(f"| {PRETTY[tag]} | {float(r['r']):g} | {f(r['win_T800'])} | {f(r['med_first'], 1)} | "
                     f"{f(r['med_window_end'], 1)} | {f(ar[0]['win_T800']) if ar else '-'} | {plateau} | {r.get('floor_flag', '0')} |")

    synth = []
    intermediate = [t for t, r in selected.items() if .15 <= float(r["win_T800"]) <= .85]
    if intermediate:
        synth.append(f"- The fine sweep finds non-saturated LOOP regimes for {', '.join(PRETTY[t] for t in intermediate)}. "
                     "These are the radii used for the direction-level ECDF and hidden-state curves.")
    else:
        synth.append("- No LOOP radius lands between 0.15 and 0.85 at T=800 in the current data; the closest available radii are shown instead.")
    if selected:
        lo = min(float(r["med_window_end"]) for r in selected.values() if np.isfinite(float(r["med_window_end"])))
        hi = max(float(r["med_window_end"]) for r in selected.values() if np.isfinite(float(r["med_window_end"])))
        synth.append(f"- Across the selected radii, the median time to complete a sustained window spans {lo:.0f}–{hi:.0f} steps. "
                     "This is the useful dynamic range that was mostly missing from the first report.")
    plateau_tags = []
    for tag in TAGS:
        sig_counts = {}
        for x in fine:
            if x["tag"] == tag and x["mode"] == "loop":
                sig_counts[x["response_sig"]] = sig_counts.get(x["response_sig"], 0) + 1
        sizes = [n for n in sig_counts.values() if n > 1]
        if sizes:
            plateau_tags.append(f"{PRETTY[tag]} (largest {max(sizes)} radii)")
    if plateau_tags:
        synth.append("- Some radii lie on unresolved response plateaus: " + ", ".join(plateau_tags) +
                     ". Those values are retained as measurements but are not interpreted as precisely tunable thresholds.")
    floor_tags = sorted(set(PRETTY[r["tag"]] for r in fine if int(r.get("floor_flag", 0) or 0)))
    if floor_tags:
        synth.append("- Floor-flagged LOOP runs have token divergence without a resolved first-step hidden response: " +
                     ", ".join(floor_tags) + ". They are excluded from slow-regime selection when cleaner radii are available.")
    # Trained/Base contrasts at zero and positive radius.
    diffs0, diffs_pos = [], []
    for R in sorted(set(r["R"] for r in match)):
        for mode in ("ar", "loop"):
            for r in sorted(set(x["r"] for x in match)):
                a = [x for x in match if x["tag"] == "inkling_bf16" and x["mode"] == mode and x["R"] == R and x["r"] == r]
                b = [x for x in match if x["tag"] == "inkling_base_bf16" and x["mode"] == mode and x["R"] == R and x["r"] == r]
                if a and b:
                    d = abs(float(a[0]["win_frac"]) - float(b[0]["win_frac"]))
                    (diffs0 if float(r) == 0 else diffs_pos).append(d)
    if diffs0:
        synth.append(f"- The matched Inkling trained/Base grid includes {len(diffs0)} zero-radius cells; their mean absolute window-fraction difference is "
                     f"{np.mean(diffs0):.2f}. This is the direct floor comparison, not an inference from a fitted offset.")
    if diffs_pos:
        synth.append(f"- At positive radius, the mean absolute trained/Base window-fraction difference is {np.mean(diffs_pos):.2f} across the matched cells. "
                     "The phase maps show whether that average hides loop-count-specific reversals.")
    if mp:
        diffs = []
        for tag in set(r["tag"] for r in mp):
            for mode in ("ar", "loop"):
                for r in sorted(set(x["r"] for x in mp if x["tag"] == tag and x["mode"] == mode)):
                    p1 = [x for x in mp if x["tag"] == tag and x["mode"] == mode and x["r"] == r and x["prompt_idx"] == "1"]
                    p2 = [x for x in mp if x["tag"] == tag and x["mode"] == mode and x["r"] == r and x["prompt_idx"] == "2"]
                    if p1 and p2:
                        diffs.append(abs(float(p1[0]["win_T800"]) - float(p2[0]["win_T800"])))
        if diffs:
            synth.append(f"- Prompt 1 versus prompt 2 differs by {np.mean(diffs):.2f} on average in T=800 window fraction at the replicated low radii. "
                         "The per-model curves show where the ordering is stable and where it is not.")
    temp = [r for r in rows if r["phase"] == "temp"]
    if temp:
        intermediate_temp = [r for r in temp if .15 <= float(r["win_T800"]) <= .85]
        if intermediate_temp:
            tags = sorted(set(r["tag"] for r in intermediate_temp))
            synth.append(f"- Feedback temperature produces intermediate LOOP window fractions in {', '.join(PRETTY[t] for t in tags)}. "
                         "This is a second control axis for avoiding the saturated corner when radius alone is insufficient.")
        low = [r for r in temp if float(r["temp"]) <= .1]
        high = [r for r in temp if float(r["temp"]) == 1.0]
        if low and high:
            synth.append(f"- At temperature <=0.1, the mean LOOP window fraction is {np.mean([float(r['win_T800']) for r in low]):.2f}; "
                         f"at temperature 1.0 it is {np.mean([float(r['win_T800']) for r in high]):.2f} over the matched radii. "
                         "The temperature panels show whether this change is uniform across models.")

    values = {
        "{{GENERATED_UTC}}": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "{{SLOW_TABLE}}": "\n".join(table),
        "{{SYNTHESIS}}": "\n".join(synth),
    }
    text = TEMPLATE.read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace(k, v)
    OUT_MD.write_text(text, encoding="utf-8")
    (OUT_DIR / "looped_report_v2.md").write_text(text.replace("](looped_report_v2/figures/", "](figures/"), encoding="utf-8")
    print("Wrote", OUT_MD, "and", OUT_DIR / "looped_report_v2.md")


if __name__ == "__main__":
    main()
