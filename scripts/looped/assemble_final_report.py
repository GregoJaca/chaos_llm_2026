"""Assemble the final figure-first looped-LM report and compile its PDF."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "results" / "looped_expanded"
ANALYSIS = ROOT / "analysis"
FIG = ROOT / "final_figures"
TEMPLATE = HERE / "final_report_template.md"
OUT_MD = REPO / "looped_report_final.md"
OUT_DIR = REPO / "looped_report"
OUT_FIG = OUT_DIR / "figures"

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32", "sensenova_fp32",
        "inkling_fp32", "inkling_base_fp32"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125",
    "sensenova_fp32": "SenseNova-Loop-9B", "inkling_fp32": "Inkling-2-Mini",
    "inkling_base_fp32": "Inkling-2-Mini-Base",
}


def f(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return f"{v:.{nd}f}" if np.isfinite(v) else "-"


def fi(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return str(int(v)) if np.isfinite(v) and v.is_integer() else (f"{v:.1f}" if np.isfinite(v) else "-")


def med(vals):
    a = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    return float(np.median(a)) if a else float("nan")


def md(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def get(rows, phase, tag, mode, r=None, R=None, pi=None, temp=None, seed=None):
    for x in rows:
        if x["phase"] != phase or x["tag"] != tag or x["mode"] != mode:
            continue
        if r is not None and float(x["r"]) != float(r):
            continue
        if R is not None and int(x["R"]) != int(R):
            continue
        if pi is not None and int(x["prompt_idx"]) != int(pi):
            continue
        if temp is not None and not np.isclose(float(x["temp"]), float(temp)):
            continue
        if seed is not None and int(x["seed"]) != int(seed):
            continue
        return x
    return None


def select_radius(rows, tag):
    rr = [r for r in rows if r["tag"] == tag and r["mode"] == "loop"
          and r["phase"] in ("fine", "ultrafine") and float(r["r"]) > 0]
    clean = [r for r in rr if not int(r.get("floor_flag", 0) or 0)]
    unique = [r for r in clean if sum(1 for x in rr if x["response_sig"] == r["response_sig"]) == 1]
    return min(unique or clean or rr, key=lambda r: abs(float(r["win_T800"]) - .5))


def main():
    rows = list(csv.DictReader(open(ANALYSIS / "expanded_summary.csv", encoding="utf-8")))
    OUT_DIR.mkdir(parents=True, exist_ok=True); OUT_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ANALYSIS / "expanded_summary.csv", OUT_DIR / "expanded_summary.csv")
    shutil.copy2(REPO / "looped_expanded_methods.md", OUT_DIR / "looped_expanded_methods.md")
    required = [
        "final_fine_ar_horizon.png", "final_fine_loop_horizon.png", "final_fine_ar_latency.png",
        "final_fine_loop_latency.png", "final_fine_dh0_plateaus.png", "final_fine_effective_radius.png",
        "final_fine_hidden_vs_token.png", "final_fine_growth_timescales.png", "final_fine_first_ecdf.png",
        "final_fine_window_ecdf.png", "final_fine_selected_dh.png", "final_fine_selected_dh_normalized.png",
        "final_fine_pass_growth.png", "final_temp_win.png", "final_temp_first.png", "final_temp_window.png",
        "final_temp_pass.png", "final_temp_horizon.png", "final_temp_margin_geometry.png", "final_temp_prompt_heatmap.png", "final_temp_seed_scatter.png",
        "final_temp_R_interaction.png", "final_rand_init_compare.png",
        "final_rR_phase_maps.png", "final_rR_latency_maps.png", "final_rR_lines.png",
        "final_rR_pass_growth.png", "final_rR_hidden_gain.png", "final_rR_exit.png", "final_match_win_phase.png",
        "final_match_latency_phase.png", "final_match_trained_base_win.png", "final_match_prompt_consistency.png",
        "final_match_pass_growth.png", "final_match_layer_pass.png", "final_match_token_rqa.png",
        "final_inkling_zero_radius_floor.png", "final_match_zero_radius_maps.png",
        "final_inkling_fp32_horizon.png", "final_inkling_fp32_latency.png", "final_mp_radius_prompts.png",
        "final_margin_regulation.png", "final_fsle.png",
    ]
    if any(r["phase"] == "temp_confirm" for r in rows):
        required += ["final_temp_confirm.png", "final_temp_confirm_latency.png"]
    if any(r["phase"] == "temp" and r["tag"] == "huginn_fp32" for r in rows):
        required += ["final_huginn_temp.png"]
    if any(r["phase"] == "temp_R2_mp" for r in rows):
        required += ["final_temp_R2_prompts.png"]
    if any(r["phase"] == "seed_rep" for r in rows):
        required += ["final_inkling_seed_replication.png"]
    if any(r["phase"] == "rand_init_seed" for r in rows):
        required += ["final_rand_init_seed.png"]
    missing = [x for x in required if not (FIG / x).exists()]
    if missing:
        raise FileNotFoundError(f"Missing final figures: {missing}")
    for name in required:
        shutil.copy2(FIG / name, OUT_FIG / name)
    rp_map = {
        "exp_rp_ouro_loop_R.png": "final_rp_ouro_loop_R.png",
        "exp_pca_ouro_ar_loop.png": "final_pca_ouro_ar_loop.png",
        "exp_rp_huginn_loop_R.png": "final_rp_huginn_loop_R.png",
        "exp_pca_huginn_ar_loop.png": "final_pca_huginn_ar_loop.png",
        "exp_rp_inkling_trained_base.png": "final_rp_inkling_trained_base.png",
        "exp_pca_inkling_trained_base.png": "final_pca_inkling_trained_base.png",
    }
    for src, dst in rp_map.items():
        if not (FIG / src).exists():
            raise FileNotFoundError(FIG / src)
        shutil.copy2(FIG / src, OUT_FIG / dst)

    summary = [
        r"- The AR threshold is real but not a single number: it moves with horizon, prompt, and loop count, and precision can hide its location. Ouro-1.4B transitions over \(r=0.1\)–\(1\), Ouro-2.6B over \(r=1\)–\(3\), and Huginn over \(r=30\)–\(100\).",
        r"- Ouro-2.6B has a clean ultrafine partial regime at \(r=3\times10^{-10}\): 81.25% window divergence, median first flip 45, median window completion 83, with a resolved \(dh(0)\). The nearby \(r=10^{-10}\) point is floor-flagged and is not treated as a clean threshold.",
        r"- FP32 removes the bfloat16 floor in Inkling. At \(r=0.001\), trained Inkling LOOP has 46.9% window divergence with median first flip 630 and median window completion 663; AR has 50% with median first flip 657. Seeds 7102 and 7103 replicate the slow partial regime and its latency. The matched bfloat16 grid diverges even at \(r=0\), so those zero-radius runs are treated as numerical-floor artifacts.",
        r"- The pretrained Inkling Base checkpoint is not a random initialization and is not more stable in LOOP: at \(r=0.001\), Base reaches 100% window divergence with median first flip 32, while trained Inkling is still partial and slow. Seeds 7102 and 7103 replicate this contrast; Base AR remains stable.",
        r"- Temperature is a second stability axis. Ouro and Huginn occupy a bounded instability window rather than diverging monotonically with temperature; high temperature suppresses divergence again. The transition depends strongly on prompt, seed, and direction count: at Ouro-2.6B \(r=0.001\), \(\theta=0.25\) diverges on prompts 0, 3, and 4 but not on prompts 1 and 2.",
        r"- Seeded random-initialization controls are strongly checkpoint-specific. Ouro-1.4B random weights diverge quickly even at \(\theta=2\), where trained weights suppress divergence, whereas Ouro-2.6B random LOOP controls remain stable at the selected cells. High-temperature stabilization is training-dependent rather than a generic property of expected-embedding feedback.",
        r"- Loop count \(R\) is a genuine control parameter, but not a monotonic dial: Ouro-1.4B AR is non-monotonic in \(R\), and Huginn LOOP at \(r=0.1\) is stable at \(R=2\), fully divergent at \(R=4\), stable again at \(R=8\), and divergent at \(R=16\).",
        r"- The results extend `main.tex`: the AR threshold remains useful, but margin regulation is conditional rather than sufficient—high temperature gives low normalized margin with collapsing feedback gain. Looped models also add slow regimes, precision-hidden dynamics, and a trained/Base contrast that differs from the earlier random-control behavior.",
    ]

    old_new = md([
        ("AR divergence", "Threshold crossing at low-margin tokens; TF/replay remove sustained divergence", "Confirmed, but threshold depends on horizon, prompt, and R; precision can obscure it"),
        ("Closed loop", "Amplifies, then saturates in trained models", "Can be fast, delayed, partial, or suppressed by temperature and R"),
        ("Random control", "randQwen stays low-margin and amplifies slowly", "Pretrained Inkling Base is faster than trained Inkling in LOOP; not equivalent to random init"),
        ("Precision", "Roundoff floor discussed", "FP32 reveals slow Inkling regimes hidden by bfloat16"),
        ("Recurrence", "DET/LAM descriptive, not chaos proof", "Same interpretation; RP/PCA included as descriptive diagnostics"),
    ], ["Topic", "Earlier main.tex", "New looped-model result"])

    protocol = md([
        ("Ouro-1.4B", "FP32", "24", "2048", "4", "fine K=32 + ultrafine K=16, T=800; x11 T<=500 K<=8"),
        ("Ouro-2.6B", "FP32", "48", "2048", "4", "fine K=32 + ultrafine K=16, T=800; x11 T<=400 K<=4"),
        ("Huginn-0125", "FP32", "8", "5280", "4", "fine K=32 + ultrafine K=16, T=800"),
        ("SenseNova-Loop-9B", "FP32", "32", "4096", "2", "fine K=32 + ultrafine K=16, T=800"),
        ("Inkling-2-Mini", "FP32 / bf16", "24", "2304", "3", "FP32 fine K=32 + ultrafine K=16; bf16 matched grid"),
        ("Inkling-2-Mini-Base", "FP32 / bf16", "24", "2304", "3", "FP32 fine K=32 + ultrafine K=16; bf16 matched grid"),
    ], ["Model", "dtype", "layers", "hidden", "selected R", "main grid"])

    slow_specs = [
        ("Ouro-1.4B", "ultrafine", "ouro14_fp32", "loop", 3e-10, 4, 1.0),
        ("Ouro-2.6B", "ultrafine", "ouro26_fp32", "loop", 3e-10, 4, 1.0),
        ("Huginn-0125", "ultrafine", "huginn_fp32", "loop", 1e-8, 4, 1.0),
        ("SenseNova-Loop-9B", "fine", "sensenova_fp32", "loop", .001, 2, 1.0),
        ("Inkling trained", "fine", "inkling_fp32", "loop", .001, 3, 1.0),
        ("Inkling trained", "fine", "inkling_fp32", "ar", .001, 3, 1.0),
        ("Inkling Base", "fine", "inkling_base_fp32", "loop", .001, 3, 1.0),
        ("Ouro-1.4B", "temp", "ouro14_fp32", "loop", .01, 4, .25),
        ("Ouro-2.6B", "temp", "ouro26_fp32", "loop", .001, 4, .5),
    ]
    slow = []
    for label, phase, tag, mode, r, R, temp in slow_specs:
        x = get(rows, phase, tag, mode, r=r, R=R, pi=0, temp=temp)
        if x is None:
            continue
        slow.append((label, f"{r:g}", R, f"{temp:g}", x["T"], x["K"], f(x["win_T800"]),
                     fi(x["med_first"]), fi(x["med_window_end"]), f(x["dh_0"], 5), x.get("floor_flag", "0")))
    slow_table = md(slow, ["Model", "r", "R", "theta", "T", "K", "win", "first", "window", "dh0", "floor"])

    match = []
    for tag, label in (("inkling_bf16", "trained"), ("inkling_base_bf16", "Base")):
        for r in (0.0, 10.0, 30.0, 100.0):
            for mode in ("ar", "loop"):
                x = get(rows, "match", tag, mode, r=r, R=3, pi=0)
                if x is None:
                    continue
                match.append((label, f"{r:g}", mode.upper(), f(x["win_frac"]), fi(x["med_first"]),
                              fi(x["med_window_end"]), f(x.get("pass_growth_t0"), 3),
                              f(x.get("pass_growth_tend"), 3), f(x.get("rqa_det"), 3), fi(x.get("uniq_top1"))))
    match_table = md(match, ["Checkpoint", "r", "mode", "win", "first", "window", "g0", "gT", "DET", "unique"])

    prompt = []
    for tag, label, cells in (("ouro14_fp32", "Ouro-1.4B", [(0.05, .1), (0.1, .01), (0.25, .01), (2.0, .1)]),
                               ("ouro26_fp32", "Ouro-2.6B", [(0.5, .001), (1.0, .001), (0.25, .01), (2.0, .001)])):
        for temp, r in cells:
            vals = []
            for pi in range(5):
                x = get(rows, "temp", tag, "loop", r=r, R=4, pi=0, temp=temp) if pi == 0 else None
                if pi > 0:
                    for ph in ("temp_mp", "temp_mp2"):
                        x = get(rows, ph, tag, "loop", r=r, R=4, pi=pi, temp=temp)
                        if x is not None:
                            break
                vals.append(f(x["win_T400"]) if x else "-")
            prompt.append((label, f"{temp:g}", f"{r:g}", *vals))
    prompt_table = md(prompt, ["Model", "theta", "r", "p0", "p1", "p2", "p3", "p4"])

    rp = []
    for tag, label, phase, r, R in (("ouro14_fp32", "Ouro-1.4B", "rR", .1, 4),
                                     ("ouro26_fp32", "Ouro-2.6B", "rR", .1, 4),
                                     ("huginn_fp32", "Huginn-0125", "rR", 10.0, 4),
                                     ("inkling_bf16", "Inkling trained", "match", 30.0, 3),
                                     ("inkling_base_bf16", "Inkling Base", "match", 30.0, 3)):
        x = get(rows, phase, tag, "loop", r=r, R=R, pi=0)
        if x is None:
            continue
        rp.append((label, f(x.get("rqa_det"), 3), f(x.get("rqa_lam"), 3), f(x.get("rqa_entr"), 3),
                   f(x.get("rqa_lmean"), 2), f(x.get("rqa_tt"), 2),
                   f"{x.get('loop_detected','0')}/{x.get('loop_period','') or '-'}"))
    rp_table = md(rp, ["Run", "DET", "LAM", "ENTR", "L mean", "TT", "token loop"])

    values = {
        "{{GENERATED_UTC}}": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "{{SUMMARY}}": "\n".join(summary),
        "{{OLD_NEW_TABLE}}": old_new,
        "{{PROTOCOL_TABLE}}": protocol,
        "{{SLOW_TABLE}}": slow_table,
        "{{MATCH_TABLE}}": match_table,
        "{{PROMPT_TABLE}}": prompt_table,
        "{{RP_TABLE}}": rp_table,
    }
    text = TEMPLATE.read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace(k, v)
    leftover = [x for x in ("{{GENERATED_UTC}}", "{{SUMMARY}}", "{{OLD_NEW_TABLE}}", "{{PROTOCOL_TABLE}}",
                            "{{SLOW_TABLE}}", "{{MATCH_TABLE}}", "{{PROMPT_TABLE}}", "{{RP_TABLE}}") if x in text]
    if leftover:
        raise RuntimeError(f"Unreplaced placeholders: {leftover}")
    OUT_MD.write_text(text, encoding="utf-8")
    (OUT_DIR / "looped_report_final.md").write_text(text.replace("](looped_report/figures/", "](figures/"), encoding="utf-8")
    subprocess.run(["python", str(REPO / "scripts" / "build_looped_pdf.py"), "--src", str(OUT_MD),
                    "--out-dir", str(OUT_DIR), "--title", "Looped language models II: slow divergence and control"], check=True)
    shutil.copy2(OUT_DIR / "looped_report_final.pdf", OUT_DIR / "looped_report.pdf")
    bundle = OUT_DIR / "looped_expanded_analysis_bundle.zip"
    report_figs = sorted(set(required + list(rp_map.values())))
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_MD, "looped_report_final.md")
        zf.write(OUT_DIR / "looped_expanded_methods.md", "looped_expanded_methods.md")
        zf.write(OUT_DIR / "expanded_summary.csv", "expanded_summary.csv")
        for rel in ("scripts/looped/expanded_analysis.py", "scripts/looped/final_analysis.py",
                    "scripts/looped/expanded_rp_figures.py", "scripts/looped/assemble_final_report.py",
                    "scripts/looped/validate_final_report.py", "scripts/looped/final_report_template.md",
                    "scripts/build_looped_pdf.py"):
            zf.write(REPO / rel, rel)
        for name in report_figs:
            zf.write(OUT_FIG / name, f"figures/{name}")
    print("updated", OUT_DIR / "looped_report.pdf")
    print("wrote", bundle)


if __name__ == "__main__":
    main()
