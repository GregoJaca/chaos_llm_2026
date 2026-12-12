"""Generate the fit tables (Markdown, LaTeX, CSV) from final_fits.json."""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = json.load(open(os.path.join(HERE, "analysis_loop_fit", "final_fits.json")))
HILL1 = json.load(open(os.path.join(HERE, "analysis_loop_fit", "fits_l1600.json")))
OUT = os.path.join(HERE, "analysis_loop_fit", "out")
os.makedirs(OUT, exist_ok=True)

ORDER = ["DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B", "Phi-4-mini",
         "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B", "Phi-4", "Mamba-130m",
         "Pythia-410m", "randQwen"]
KEYS = [m + "__L1600" for m in ORDER]

FMT = {
    "hill1": ["A", "tau", "beta"],
    "powsat2": ["A", "beta"],
    "hill2": ["A1", "tau1", "A2", "tau2", "beta"],
    "hill2b": ["A1", "tau1", "A2", "tau2", "beta1", "beta2"],
    "hill_creep": ["A", "tau", "beta", "lambda"],
    "hill2_fix20": ["A1", "tau1", "A2", "tau2"],
    "rise_decay": ["c", "A", "t1", "t2"],
}
TEXNAME = {"hill1": r"Hill", "powsat2": r"sat. power", "hill2": r"2-ch Hill",
           "hill2b": r"2-ch Hill$_{\beta}$", "hill_creep": r"Hill+creep",
           "hill2_fix20": r"two-step", "rise_decay": r"rise--decay"}


TEXSYM = {"A": "A", "A1": "A_1", "A2": "A_2", "tau": r"\tau", "tau1": r"\tau_1",
          "tau2": r"\tau_2", "beta": r"\beta", "beta1": r"\beta_1", "beta2": r"\beta_2",
          "lambda": r"\lambda", "c": "c", "t1": "t_1", "t2": "t_2"}


def pstr(rec, tex=False):
    ps = rec["p"]
    ses = rec.get("se", [np.nan] * len(ps))
    names = FMT[rec["name"]]
    out = []
    for nm, v, s in zip(names, ps, ses):
        if tex:
            sym = TEXSYM.get(nm, nm)
            val = rf"${sym}={v:.3g}" + (rf"\pm{s:.2g}$" if np.isfinite(s) else "$")
            out.append(val)
        else:
            out.append(f"{nm}={v:.3g}±{s:.2g}" if np.isfinite(s) else f"{nm}={v:.3g}")
    return ", ".join(out)


def hill1_bic(key):
    return HILL1[key]["fits"][[f["name"] for f in HILL1[key]["fits"]].index("hill1")]["bic"]


def rows(which):
    out = []
    for key in KEYS:
        rec = F[key]
        r = rec[which]
        meta = rec["meta"]
        dbic = hill1_bic(key) - r["bic"] if which == "ratio" else np.nan
        out.append(dict(model=rec["model"], dirs=meta["n_dirs"], prompts=len(meta["prompts"]),
                        tmax=meta["tmax"], formula=TEXNAME[r["name"]], name=r["name"],
                        params=pstr(r), params_tex=pstr(r, True), r2=r["r2"],
                        r2g=r["r2_growth"],
                        tcut=(r.get("growth", {}).get("tcut", meta["tmax"])),
                        k=r["k"], dbic=dbic, bic=r["bic"]))
    return out


def write_md(which, rows_):
    title = "closed-loop response $\\log a_{\\mathrm{closed}}(t)$" if which == "closed" else "feedback ratio $L(t)=\\log(a_{\\mathrm{closed}}/a_{\\mathrm{replay}})$"
    lines = [f"# Fit table: {title}", "",
             "Data: phase-2 campaign, $T=1$, last saved layer, all matched loop/replay pairs and all available prompts.",
             "`R2` is in log space on the full saved curve; `R2g` is refit on the growth window (post-saturation tail removed).",
             ("`dBIC` is BIC(Hill, 3 par.) - BIC(selected); positive means the selected form is better."
              if which == "ratio" else "Forms are defined in `README_results.md`."), ""]
    if which == "ratio":
        lines += ["| model | dirs | prompts | t_max | formula | parameters | R2 | R2g | t_cut | k_BIC | dBIC |",
                  "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|"]
    else:
        lines += ["| model | dirs | prompts | t_max | formula | parameters | R2 | R2g | t_cut | k_BIC |",
                  "|---|---:|---:|---:|---|---|---:|---:|---:|---:|"]
    for r in rows_:
        db = f"{r['dbic']:+.1f}" if np.isfinite(r["dbic"]) else "—"
        tail = f" {r['k']} | {db} |" if which == "ratio" else f" {r['k']} |"
        lines.append(f"| {r['model']} | {r['dirs']} | {r['prompts']} | {r['tmax']} | {r['formula']} | "
                     f"{r['params']} | {r['r2']:.4f} | {r['r2g']:.4f} | {r['tcut']:.0f} |{tail}")
    open(os.path.join(OUT, f"fit_table_{which}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def write_tex(which, rows_):
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{Fits to the " + ("closed-loop response $\\log a_{\\mathrm{closed}}(t)$" if which == "closed" else "feedback ratio $L(t)=\\log(a_{\\mathrm{closed}}/a_{\\mathrm{replay}})$") +
             r" at $T=1$ (last saved layer). $R^2$ is on the full saved curve, $R^2_{\rm g}$ on the growth window after removing the saturated tail.}",
             r"\label{tab:loop-fit-" + which + "}",
             r"\begin{tabular}{@{}lrrrlrrrr@{}}", r"\toprule",
             r"model & dirs & prompts & $t_{\max}$ & form & $R^2$ & $R^2_{\rm g}$ & $t_{\rm cut}$ & $k_{\rm BIC}$ \\",
             r"\midrule"]
    for r in rows_:
        lines.append(f"{r['model']} & {r['dirs']} & {r['prompts']} & {r['tmax']} & {r['formula']} & "
                     f"{r['r2']:.4f} & {r['r2g']:.4f} & {r['tcut']:.0f} & {r['k']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    open(os.path.join(OUT, f"fit_table_{which}.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def write_tex_full(which, rows_):
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Selected fits to the " + ("closed-loop response $\\log a_{\\mathrm{closed}}(t)$" if which == "closed" else "feedback ratio $L(t)=\\log(a_{\\mathrm{closed}}/a_{\\mathrm{replay}})$") +
             r" at $T=1$ (last saved layer). $H(t;\tau,\beta)=(t-1)^\beta/[\tau^\beta+(t-1)^\beta]$; `sat. power' is $A(1-t^{-\beta})$; `two-step' is $H$ with $\beta=20$; `rise--decay' is $c+A(1-e^{-t/t_1})e^{-t/t_2}$. $R^2_{\rm g}$ is on the growth window.}",
             r"\label{tab:loop-fit-full-" + which + "}",
             r"\begin{tabular}{@{}l l p{8.2cm} r r r@{}}", r"\toprule",
             r"model & form & parameters & $R^2$ & $R^2_{\rm g}$ & $k_{\rm BIC}$ \\", r"\midrule"]
    for r in rows_:
        lines.append(f"{r['model']} & {r['formula']} & {r['params_tex']} & "
                     f"{r['r2']:.4f} & {r['r2g']:.4f} & {r['k']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    open(os.path.join(OUT, f"fit_table_{which}_full.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def write_csv(which, rows_):
    with open(os.path.join(OUT, f"fit_table_{which}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dirs", "prompts", "tmax", "name", "params",
                                          "r2", "r2g", "tcut", "k", "bic", "dbic"])
        w.writeheader()
        for r in rows_:
            w.writerow({k: r[k] for k in w.fieldnames})


for which in ("ratio", "closed"):
    rr = rows(which)
    write_md(which, rr)
    write_tex(which, rr)
    write_tex_full(which, rr)
    write_csv(which, rr)
    print("\n", which)
    for r in rr:
        print(f"{r['model']:<16} {r['formula']:<14} R2={r['r2']:.4f} R2g={r['r2g']:.4f} k={r['k']} :: {r['params']}")
print("\nwrote tables to", OUT)
