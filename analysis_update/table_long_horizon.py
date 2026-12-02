"""Print the long-horizon per-model table (r, directions, divergence, response).

    python analysis_update/table_long_horizon.py [model-name ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from horizon import load_ar, load_loop, load_tf, summary
from looputil import TAGS

MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]

MODES = [("AR", "ar"), ("replay", "replay"), ("loop", "loop")]


def fmt(s):
    if s is None:
        return "        --  "
    if "frac" not in s:
        return f"   a_end={s['a_end']:8.2f}"
    med = f"{s['median']:6.0f}" if np.isfinite(s["median"]) else "    --"
    marg = ""
    if "m_onset" in s:
        marg = f"  m*={s['m_onset']:.2g}/{s['m_all']:.2g}"
    return (f"{s['frac']*100:5.1f}% ({s['frac_first']*100:5.1f}%) "
            f"med={med} a_end={s['a_end']:9.2f}{marg}")


def latex(names):
    """Booktabs table: one row per model, columns = AR / loop / replay / TF."""
    print(r"\begin{tabular}{l r r r r r r r r}")
    print(r"\toprule")
    print(r" & & \multicolumn{2}{c}{independent AR} & \multicolumn{2}{c}{closed loop}"
          r" & replay & teacher forced \\")
    print(r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}")
    print(r"model & $r$ & div.\ (\%) & median $t$ & div.\ (\%) & median $t$"
          r" & div.\ (\%) & $a(1600)$ \\")
    print(r"\midrule")
    for name in names:
        tag = TAGS[name]
        ar = summary(load_ar(tag))
        lp = summary(load_loop(tag, "loop"))
        rp = summary(load_loop(tag, "replay"))
        tf = summary(load_tf(tag))
        r = ar["r"] if ar else (lp["r"] if lp else np.nan)

        def cells(s):
            if s is None or "frac" not in s:
                return "-- & --"
            med = f"{s['median']:.0f}" if np.isfinite(s["median"]) else "--"
            return f"{s['frac']*100:.0f} & {med}"

        a = cells(ar)
        l = cells(lp)
        rp_c = f"{rp['frac']*100:.0f}" if rp and "frac" in rp else "--"
        tf_c = f"{tf['a_end']:.2f}" if tf else "--"
        print(f"{name} & {r:g} & {a} & {l} & {rp_c} & {tf_c} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    names = sys.argv[1:] or MODELS
    if names and names[0] == "--latex":
        latex(names[1:] or MODELS)
        return
    print(f"{'model':14s} {'mode':7s} {'r':>6s} {'K':>4s} {'T':>5s}  "
          f"persist (flip)        median   response")
    for name in names:
        tag = TAGS[name]
        ds = dict(ar=load_ar(tag), replay=load_loop(tag, "replay"),
                  loop=load_loop(tag, "loop"))
        for lbl, key in MODES:
            d = ds[key]
            s = summary(d)
            if s is None:
                print(f"{name:14s} {lbl:7s} {'':>6s} {'':>4s} {'':>5s}  (no data)")
                continue
            print(f"{name:14s} {lbl:7s} {s['r']:6.3g} {s['dirs']:4d} {s['T']:5d}  {fmt(s)}")
        tf = load_tf(tag)
        s = summary(tf) if tf else None
        if s:
            print(f"{name:14s} {'TF':7s} {s['r']:6.3g} {s['dirs']:4d} {s['T']:5d}  "
                  f"{'':27s} {'':6s} a_end={s['a_end']:9.2f}")
        print()


if __name__ == "__main__":
    main()
