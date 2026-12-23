"""Assemble the figure-first looped-LM report and compile looped_report.pdf."""
from __future__ import annotations

import csv
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / "results" / "looped_expanded"
DEEP = ROOT / "deep_figures"
FINAL_FIG = ROOT / "final_figures"
TEMPLATE = HERE / "final_report_template.md"
OUT_MD = REPO / "looped_report.md"
OUT_DIR = REPO / "looped_report"
OUT_FIG = OUT_DIR / "figures"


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


def md(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for old in OUT_FIG.glob("*.png"):
        old.unlink()
    shutil.copy2(ROOT / "analysis" / "expanded_summary.csv", OUT_DIR / "expanded_summary.csv")
    shutil.copy2(REPO / "looped_expanded_methods.md", OUT_DIR / "looped_expanded_methods.md")
    metrics_dir = OUT_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for csv_path in DEEP.glob("*.csv"):
        shutil.copy2(csv_path, metrics_dir / csv_path.name)

    required = [
        "deep_ar_threshold.png",
        "deep_phase_ouro14_fp32.png", "deep_phase_ouro26_fp32.png", "deep_phase_huginn_fp32.png",
        "deep_R_token_vs_state.png", "deep_R_response_curves.png", "deep_R_period.png", "deep_R_closure.png", "deep_return_maps.png",
        "deep_perturbation_subspace.png",
        "deep_layer_loc_inkling.png", "deep_layer_loc_ouro14_fp32.png",
        "deep_layer_loc_ouro26_fp32.png", "deep_layer_loc_huginn_fp32.png",
        "deep_long_inkling.png", "deep_powerlaws.png", "deep_temp_geometry.png",
        "deep_temp_trained_random.png", "deep_trained_base_geometry.png",
    ]
    if (DEEP / "deep_temp_switch.png").exists():
        required.append("deep_temp_switch.png")
    irrows = read_csv(DEEP / "deep_inkling_R.csv") if (DEEP / "deep_inkling_R.csv").exists() else []
    ir_complete = len(set(x["tag"] for x in irrows)) == 2 and (DEEP / "deep_inkling_R.png").exists()
    if ir_complete:
        required.append("deep_inkling_R.png")
    rtrows = read_csv(DEEP / "deep_R_transition_k1.csv") if (DEEP / "deep_R_transition_k1.csv").exists() else []
    rt_complete = len(rtrows) >= 8 and (DEEP / "deep_R_transition.png").exists()
    if rt_complete:
        required.append("deep_R_transition.png")
    missing = [name for name in required if not (DEEP / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing deep-dynamics figures: {missing}")
    for name in required:
        shutil.copy2(DEEP / name, OUT_FIG / name)
    shutil.copy2(FINAL_FIG / "final_inkling_zero_radius_floor.png", OUT_FIG / "final_inkling_zero_radius_floor.png")

    exec_summary = [
        r"- **Recurrence depth is a bifurcation parameter.** Ouro-1.4B enters a periodic token/state regime at $R=8$; the observed period changes from 6 at $N_{\mathrm{gen}}=600$ to 12 at $N_{\mathrm{gen}}=800$, so it is not yet a demonstrated fixed attractor. Huginn is stable at $R=2$, divergent at $R=4$, stable again at $R=8$, and divergent at $R=16$.",
        "- **Continuous feedback organizes the perturbation subspace.** At Ouro-1.4B $R=2$, LOOP concentrates variance into about two effective directions and aligns successive perturbations; AR remains high-dimensional and unaligned. LOOP norm growth peaks near $1.4\\times10^4$ at $R=5$, before the subspace broadens again at $R=8$.",
        "- **Token stability is not state stability.** Huginn $R=8$ has no sustained token divergence but about $5\\times$ hidden-state amplification. Trained Inkling LOOP fixes its argmax after step 638; its response remains elevated and rises again late, reaching roughly $5\\times10^5$ by step 3200.",
        "- **Recurrence amplifies in specific layers.** Dense layer probes show strong middle-layer pass-to-pass gain in post-trained Inkling, while Base is close to neutral.",
        "- **Large feedback temperature produces a degenerate token fixed point in trained Ouro.** Ouro-1.4B repeats EOS and Ouro-2.6B repeats a short word fragment, while random Ouro-1.4B initializations remain diffuse at the same temperature. The stabilization is learned rather than generic.",
        "- **Inkling Base is a pretrained looped checkpoint released before post-training, not a random initialization.** It diverges earlier in LOOP than the post-trained checkpoint; this is a latency result, not an inference-speed result.",
        "- **The bfloat16 $r=0$ Inkling divergence is a numerical-floor artifact.** Finite-radius claims use resolved FP32 perturbations and explicit floor controls.",
    ]

    relation = md([
        ("AR divergence", "Discrete threshold crossing at low-margin tokens", "Confirmed; threshold moves with horizon, prompt, and $R$"),
        ("Closed-loop saturation", "Trained models saturate in high-margin regimes", "Tokens can saturate while hidden states keep drifting or amplifying"),
        ("Margin regulation", "$m_t/T$ explains entry into high-margin regimes", "Useful but not sufficient: fixed tokens and high margin do not imply a fixed state"),
        ("Recurrence depth", "Not a control in the earlier manuscript", "$R$ creates periodic token regimes, open drift, and non-monotonic transitions"),
        ("Perturbation geometry", "Local block Jacobians stretch but rotate", "End-to-end LOOP feedback can align perturbations onto a low-dimensional subspace; AR does not"),
        ("Random control", "randQwen stays low-margin and amplifies slowly", "Checkpoint-specific; random Ouro-1.4B remains diffuse at high $T$, and Base is pretrained rather than random"),
        ("Recurrence plots", "DET/LAM are descriptive", "Same; used alongside return maps, periodicity, and PCA geometry"),
    ], ["Topic", "Earlier main.tex", "New looped-model result"])

    rrows = read_csv(DEEP / "deep_R_metrics.csv") if (DEEP / "deep_R_metrics.csv").exists() else []
    rtable_rows = []
    labels = {"ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125"}
    for tag in ("ouro14_fp32", "ouro26_fp32", "huginn_fp32"):
        for R in (1, 2, 4, 8):
            row = next((x for x in rrows if x["tag"] == tag and x["mode"] == "loop" and int(x["R"]) == R), None)
            if row:
                rtable_rows.append((labels[tag], R, f(row["win_frac"]), f(row["amp"], 1),
                                    fi(row["period"]), f(row["period_score"]), f(row["closure_ratio"], 3)))
    rtable = md(rtable_rows, ["Model", "R", "token win", "state amp", "period", "period score", "closure"])

    p8rows = read_csv(DEEP / "deep_R8_prompts.csv") if (DEEP / "deep_R8_prompts.csv").exists() else []
    p8table_rows = []
    for tag in ("ouro14_fp32", "ouro26_fp32"):
        for mode in ("ar", "loop"):
            vals = []
            for pi in range(5):
                row = next((x for x in p8rows if x["tag"] == tag and x["mode"] == mode and int(x["prompt"]) == pi), None)
                vals.append(f(row["win"]) if row else "-")
            if any(v != "-" for v in vals):
                p8table_rows.append((labels[tag], mode.upper(), *vals))
    p8table = md(p8table_rows, ["R=8 run", "mode", "p0", "p1", "p2", "p3", "p4"])

    lrows = read_csv(DEEP / "deep_long_inkling.csv") if (DEEP / "deep_long_inkling.csv").exists() else []
    ltable_rows = []
    for row in lrows:
        label = ("Inkling trained" if row["tag"] == "inkling_fp32" else "Inkling Base") + " " + row["mode"].upper()
        ltable_rows.append((label, fi(row["last_token_change"]), fi(row["constant_suffix"]),
                            f(row["a_800"], 1), f(row["a_1600"], 1), f(row["a_3200"], 1),
                            f(row["slope_1600_3200"], 3), fi(row["period"])))
    ltable = md(ltable_rows, ["Run", "last token change", "constant suffix", "a(800)", "a(1600)", "a(3200)", "late log-slope", "period"])

    trained_r_rows = []
    for R in range(1, 7):
        row = next((x for x in irrows if x["tag"] == "inkling_fp32" and x["mode"] == "loop" and int(x["R"]) == R), None)
        if row:
            trained_r_rows.append((R, f(row["win"]), f(row["amp"], 1), fi(row["period"]), f(row["period_score"], 3)))
    inkling_trained_r_table = md(trained_r_rows, ["R", "token win", "state amp", "period", "period score"]) if trained_r_rows else ""

    high_t = md([
        ("Ouro-1.4B", "0.5", "structured repetitive list", "0.001", "0.00"),
        ("Ouro-1.4B", "1", "repeated phrase / token", "0.018", "0.02"),
        ("Ouro-1.4B", "2", "repeated `<|endoftext|>`", "6.01", "1.00"),
        ("Ouro-1.4B", "4", "repeated `<|endoftext|>`", "6.27", "1.00"),
        ("Ouro-2.6B", "2", "repeated word fragment", "5.08", "0.01"),
        ("Ouro-2.6B", "4", "repeated word fragment", "6.36", "0.00"),
    ], ["Model", "T", "end behavior", "end entropy", "end EOS fraction"])

    if ir_complete:
        inkling_r_block = """![Inkling recurrence-depth control](looped_report/figures/deep_inkling_R.png)

**Figure 17b.** Recurrence-depth control in trained versus Base Inkling at $r=0.001$. Post-training changes how $R$ maps to token divergence, hidden-state amplification, and periodicity; Base is not simply a more stable version of the same dynamics."""
    else:
        inkling_r_block = ""

    if rt_complete:
        r_transition_block = r"""![Long-horizon recurrence-depth transition](looped_report/figures/deep_R_transition.png)

**Figure 7b.** Long-horizon Ouro-1.4B response around the prompt-0 $R=8$ regime. The $R=6$–$9$ comparison uses a common $N_{\mathrm{gen}}=800$ prefix. The $R=8$ LOOP period changes from 6 in the shorter run to 12 here, so the correct conclusion is a recurrent regime, not a proven fixed attractor."""
    else:
        r_transition_block = ""

    values = {
        "{{GENERATED_UTC}}": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "{{EXEC_SUMMARY}}": "\n".join(exec_summary),
        "{{RELATION_TABLE}}": relation,
        "{{R_TABLE}}": rtable,
        "{{R8_PROMPT_TABLE}}": p8table,
        "{{LONG_TABLE}}": ltable,
        "{{INKLING_TRAINED_R_TABLE}}": ("**Table 6.** Trained Inkling LOOP recurrence-depth sweep at $r=0.001$.\n\n" + inkling_trained_r_table + "\n\nToken divergence falls at $R=5,6$ while hidden-state amplification remains high.") if inkling_trained_r_table else "",
        "{{HIGH_T_TABLE}}": high_t,
        "{{INKLING_R_BLOCK}}": inkling_r_block,
        "{{R_TRANSITION_BLOCK}}": r_transition_block,
    }
    text = TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace(key, value)
    leftover = [key for key in values if key in text]
    if leftover:
        raise RuntimeError(f"Unreplaced placeholders: {leftover}")
    OUT_MD.write_text(text, encoding="utf-8")
    (OUT_DIR / "looped_report.md").write_text(text.replace("](looped_report/figures/", "](figures/"), encoding="utf-8")
    subprocess.run([
        "python", str(REPO / "scripts" / "build_looped_pdf.py"),
        "--src", str(OUT_MD), "--out-dir", str(OUT_DIR),
        "--title", "Looped language models II: recurrence, periodicity, and silent state drift",
    ], check=True)
    print("updated", OUT_DIR / "looped_report.pdf")


if __name__ == "__main__":
    main()
