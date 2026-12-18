"""Build compact markdown tables for looped_report.md from the analysis CSVs.

Reads  results/looped/analysis/{main_summary,calibration_runs,calibration_fits}.csv
Writes results/looped/analysis/report_tables.md and prints the same text.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

TAGS = ["ouro14_fp32", "ouro26_fp32", "huginn_fp32",
        "sensenova_bf16", "inkling_bf16", "inkling_base_bf16"]
PRETTY = {
    "ouro14_fp32": "Ouro-1.4B (FP32)",
    "ouro26_fp32": "Ouro-2.6B (FP32)",
    "huginn_fp32": "Huginn-0125 (FP32)",
    "sensenova_bf16": "SenseNova-Loop-9B (bf16)",
    "inkling_bf16": "Inkling-2-Mini (bf16)",
    "inkling_base_bf16": "Inkling-2-Mini-Base (bf16)",
}
MODES = ["ar", "tf", "loop", "replay", "crn"]
SHORT = {
    "ouro14_fp32": "Ouro-1.4B", "ouro26_fp32": "Ouro-2.6B", "huginn_fp32": "Huginn-0125",
    "sensenova_bf16": "SenseNova-Loop-9B", "inkling_bf16": "Inkling-2-Mini",
    "inkling_base_bf16": "Inkling-2-Mini-Base",
}
MODEL_CFG = {
    "ouro14_fp32": ("FP32", 4, 1.0, 12, "Ouro-1.4B"),
    "ouro26_fp32": ("FP32", 4, 3.0, 12, "Ouro-2.6B"),
    "huginn_fp32": ("FP32", 4, 100.0, 8, "Huginn-0125"),
    "sensenova_bf16": ("bf16", 2, 3.0, 14, "SenseNova-Loop-9B"),
    "inkling_bf16": ("bf16", 3, 100.0, 15, "Inkling-2-Mini"),
    "inkling_base_bf16": ("bf16", 3, 100.0, 15, "Inkling-2-Mini-Base"),
}


def fnum(s, nd=2, dash="-"):
    try:
        v = float(s)
    except Exception:
        return dash
    if not math.isfinite(v):
        return dash
    return f"{v:.{nd}f}"


def fint(s, dash="-"):
    try:
        v = float(s)
    except Exception:
        return dash
    if not math.isfinite(v):
        return dash
    return f"{int(v)}"


def fmed(s, dash="-"):
    try:
        v = float(s)
    except Exception:
        return dash
    if not math.isfinite(v):
        return dash
    return f"{int(v)}" if float(v).is_integer() else f"{v:.1f}"


def md(rows, header):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=os.path.join("results", "looped"))
    args = ap.parse_args()
    adir = os.path.join(args.runs_root, "analysis")
    rows = list(csv.DictReader(open(os.path.join(adir, "main_summary.csv"))))
    calib = list(csv.DictReader(open(os.path.join(adir, "calibration_runs.csv"))))
    fits = list(csv.DictReader(open(os.path.join(adir, "calibration_fits.csv"))))
    out = []

    # 1. model/protocol table
    arch = {
        "ouro14_fp32": (24, 2048, 4),
        "ouro26_fp32": (48, 2048, 4),
        "huginn_fp32": (8, 5280, 32),
        "sensenova_bf16": (32, 4096, 2),
        "inkling_bf16": (24, 2304, 3),
        "inkling_base_bf16": (24, 2304, 3),
    }
    t = []
    for tag in TAGS:
        dt, R, r, lay, _ = MODEL_CFG[tag]
        nl, hs, dr = arch[tag]
        t.append((PRETTY[tag], dt, nl, hs, dr, R, f"{r:g}", lay, 16, 400))
    out.append("### Table 1. Models and calibrated protocol\n")
    out.append(md(t, ["Model", "dtype", "layers", "hidden", "native R", "selected R",
                      "radius r", "probed layers", "K", "T"]))
    out.append("")

    # 2. calibration divergence by r (AR) + loop win fraction
    out.append("### Table 2. Calibration sweeps (window-diverged fraction)\n")
    t = []
    for tag in TAGS:
        rr = sorted([c for c in calib if c["tag"] == tag and c["mode"] == "ar"
                     and c["subset"] == "sweep"], key=lambda c: float(c["r"]))
        vals = []
        for c in rr:
            lw = next((x["win_frac"] for x in calib if x["tag"] == tag and x["mode"] == "loop"
                       and x["subset"] == "sweep" and x["r"] == c["r"]), "nan")
            vals.append(f"{float(c['r']):g}: {fnum(c['win_frac'])}/{fnum(lw)}")
        if rr:
            c0 = rr[0]
            t.append((PRETTY[tag], c0["T"], c0["K"], c0["R"], "; ".join(vals)))
    out.append(md(t, ["Model", "T", "K", "R", "r: AR win / LOOP win"]))
    out.append("Ouro-1.4B used T=300 K=16; Inkling-2-Mini used T=100 K=8. "
               "Inkling-2-Mini's T=300 K=16 long-horizon sweep (`sweep_lh`) is reported in the text and Fig. 3.\n")
    out.append("")

    # 3. fits tables (compact enough for an A4 report)
    out.append("### Table 3a. BIC-selected fits of window divergence versus radius\n")
    t = []
    for tag in TAGS:
        for mode in ("ar", "loop"):
            fs = [f for f in fits if f["tag"] == tag and f["mode"] == mode and f["quantity"] == "win_frac"]
            if not fs:
                continue
            f = fs[0]
            rc = f.get("note", "").split(";rc=")[-1] if "rc=" in f.get("note", "") else ""
            r50 = f.get("r50", "")
            if mode == "loop" and fnum(f["r2"], 4) != "-" and float(f["r2"]) < 0.5:
                r50 = rc = ""
            t.append((PRETTY[tag], mode.upper(), f["best"], f["params"], f["r2"], r50, rc))
    out.append(md(t, ["Model", "mode", "family", "parameters", "R2", "r50", "r_c"]))
    out.append("For Hill: $y=c+a r^b/(k^b+r^b)$; for loglogistic0: $y=a/[1+(r/k)^b]$. "
               "$r_c=k$ is the half-rise radius. Saturated or flat curves are not given a threshold interpretation.\n")
    out.append("### Table 3b. Fits of initial readout response dh0 versus radius\n")
    t = []
    for tag in TAGS:
        for mode in ("ar", "loop"):
            fs = [f for f in fits if f["tag"] == tag and f["mode"] == mode and f["quantity"] == "dh0"]
            if not fs:
                continue
            f = fs[0]
            n = f.get("note", "")
            po = n.split("power+offset[")[-1].rstrip("]") if "power+offset[" in n else ""
            t.append((PRETTY[tag], mode.upper(), f["best"], f["params"], f["r2"], po or "-"))
    out.append(md(t, ["Model", "mode", "family", "parameters", "R2", "power+offset parameters"]))
    out.append("Linear: $y=a+br$; power: $y=ar^b$; power+offset: $y=c+ar^b$. "
               "A nonzero offset is consistent with a numerical floor, but is not by itself proof of one.\n")
    out.append("")

    # 4a. main divergence table, one row per model/mode
    out.append("### Table 4a. Main five-mode divergence and readout response (T=400, K=16)\n")
    t = []
    for tag in TAGS:
        for m in MODES:
            r = next((x for x in rows if x["phase"] == "main" and x["tag"] == tag and x["mode"] == m), None)
            if not r:
                continue
            t.append((SHORT[tag], m.upper(), fnum(r["any_frac"]), fnum(r["win_frac"]), fmed(r["med_first"]),
                      fnum(r["dh_t0"]), fnum(r["dh_tend"]), fnum(r["amp_end0"]),
                      f"{r.get('loop_detected', '0')}/{r.get('loop_period', '') or '-'}", fnum(r.get("rqa_det"))))
    out.append(md(t, ["Model", "mode", "any", "win", "med first", "dh0", "dh(T)", "amp", "token loop", "read DET"]))
    out.append("`token loop` is detector flag / period; `0/-` means no terminal loop was detected. `amp` is $dh(T-1)/dh(0)$.\n")
    out.append("")
    out.append("### Table 4b. Main within-token pass dynamics and token diversity\n")
    t = []
    for tag in TAGS:
        for m in MODES:
            r = next((x for x in rows if x["phase"] == "main" and x["tag"] == tag and x["mode"] == m), None)
            if not r:
                continue
            t.append((SHORT[tag], m.upper(), fnum(r.get("pass_growth_geom_t0"), 3),
                      fnum(r.get("pass_growth_geom_tend"), 3), fnum(r.get("href_cos_firstlast"), 3),
                      fnum(r.get("href_norm_growth"), 3), fint(r["uniq_top1"])))
    out.append(md(t, ["Model", "mode", "pass growth t0", "pass growth t=T", "cos p0,pLast",
                      "norm growth", "unique top-1"]))
    out.append("")

    # 5. random-init matched horizon
    out.append("### Table 5. Trained vs random-init, matched first 250 steps (window-diverged fraction)\n")
    t = []
    for tag in TAGS:
        vals = []
        for m in MODES:
            tr = next((r for r in rows if r["phase"] == "main" and r["tag"] == tag and r["mode"] == m), None)
            rd = next((r for r in rows if r["phase"] == "main_rand" and r["tag"] == tag and r["mode"] == m), None)
            vals.append(f"{fnum(tr['win_frac_250']) if tr else '-'} / {fnum(rd['win_frac_250']) if rd else '-'}")
        t.append([SHORT[tag]] + vals)
    out.append(md(t, ["Model"] + [f"{m.upper()} tr/rand" for m in MODES]))
    out.append("")

    # 6. R-sweep table
    out.append("### Table 6. R-sweeps at calibrated radius\n")
    t = []
    for tag in TAGS:
        rs = [r for r in rows if r["phase"] == "rsweep" and r["tag"] == tag]
        for R in sorted(set(int(r["R"]) for r in rs)):
            ar = next((r for r in rs if int(r["R"]) == R and r["mode"] == "ar"), None)
            lp = next((r for r in rs if int(r["R"]) == R and r["mode"] == "loop"), None)
            if not ar or not lp:
                continue
            t.append((SHORT[tag], R, fnum(ar["any_frac"]), fnum(ar["win_frac"]), fmed(ar["med_first"]),
                      fnum(lp["any_frac"]), fnum(lp["win_frac"]), fmed(lp["med_first"]),
                      fnum(ar["dh_t0"]), fnum(lp["dh_t0"])))
    out.append(md(t, ["Model", "R", "AR any", "AR win", "AR medT", "LOOP any", "LOOP win",
                      "LOOP medT", "AR dh0", "LOOP dh0"]))
    out.append("")

    text = "\n".join(out)
    with open(os.path.join(adir, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
