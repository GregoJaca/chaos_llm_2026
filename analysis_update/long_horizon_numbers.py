"""Emit every number used in the long-horizon prose, from the final campaign.

    LONG2_ONLY=1 python analysis_update/long_horizon_numbers.py

Prints one block per model (AR / loop / replay / TF) and aggregate ranges that
can be pasted into the section text.  Nothing here is hard-coded: if a run is
missing the line says so.
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from horizon import load_ar, load_loop, load_tf, div_stats, summary
from looputil import TAGS

MODELS = [
    "DeepSeek-1.5B", "Qwen2.5-3B", "Qwen3-4B", "Qwen3.5-2B",
    "Phi-4-mini", "DeepSeek-14B", "Qwen3-14B", "Qwen3.5-9B",
    "Phi-4", "Mamba-130m", "Pythia-410m", "randQwen",
]


def block(name):
    tag = TAGS[name]
    ar = load_ar(tag)
    lp = load_loop(tag, "loop")
    rp = load_loop(tag, "replay")
    tf = load_tf(tag)
    r = ar["r"] if ar else (lp["r"] if lp else np.nan)
    print(f"\n=== {name}  (tag={tag}, r={r:g}) ===")
    out = {}
    for lbl, d in (("AR", ar), ("loop", lp), ("replay", rp)):
        s = summary(d)
        if s is None:
            print(f"  {lbl:6s} no data")
            continue
        out[lbl] = s
        line = (f"  {lbl:6s} K={s['dirs']:4d} T={s['T']:5d} "
                f"persist={s['frac']*100:5.1f}% first={s['frac_first']*100:5.1f}% "
                f"med={s['median']:6.0f} p10={s['p10']:6.0f} p90={s['p90']:6.0f} "
                f"a_end={s['a_end']:9.2f}")
        if "m_onset" in s:
            line += f" m*={s['m_onset']:.4g} m_all={s['m_all']:.4g}"
        print(line)
        st = div_stats(d["top1_rows"])
        on = st["onset"]
        ok = on >= 0
        if ok.any():
            c = Counter(on[ok].tolist()).most_common(3)
            tot = ok.sum()
            tops = ", ".join(f"t={t}:{n}/{tot}" for t, n in c)
            print(f"         onsets: {tops}")
            # per-direction response growth at onset vs end
            print(f"         ham={s['ham']:.3f}")
    if tf is not None:
        st = summary(tf)
        print(f"  TF     K={st['dirs']:4d} T={st['T']:5d} a_end={st['a_end']:9.2f}")
    return out


def main():
    allm = {name: block(name) for name in MODELS}
    print("\n\n=== AGGREGATES ===")
    for lbl in ("AR", "loop", "replay"):
        fr = [s[lbl]["frac"] for s in allm.values() if lbl in s]
        md = [s[lbl]["median"] for s in allm.values() if lbl in s and np.isfinite(s[lbl]["median"])]
        if fr:
            line = (f"{lbl:6s} models={len(fr)} frac {min(fr)*100:.0f}-{max(fr)*100:.0f}% "
                    f"(median {np.median(fr)*100:.0f}%)")
            if md:
                line += (f" | onset median {min(md):.0f}-{max(md):.0f} "
                         f"(median {np.median(md):.0f})")
            print(line)
    # TF response range
    tfv = [summary(load_tf(TAGS[n]))["a_end"] for n in MODELS if load_tf(TAGS[n])]
    if tfv:
        print(f"TF     a_end {min(tfv):.2f}-{max(tfv):.2f}")
    print("\nGrowth over the no-feedback TF level (a_end ratio):")
    for n in MODELS:
        tf = summary(load_tf(TAGS[n]))
        if not tf:
            continue
        row = [n]
        for lbl in ("AR", "loop", "replay"):
            s = allm[n].get(lbl)
            row.append(f"{lbl}={s['a_end']/tf['a_end']:8.1f}x" if s else f"{lbl}=--")
        print("  " + "  ".join(row))
    # AR onset at a single dominant decision point
    print("\nDominant decision point (share of diverged directions):")
    for n in MODELS:
        d = load_ar(TAGS[n])
        if d is None:
            continue
        st = div_stats(d["top1_rows"])
        on = st["onset"]
        ok = on >= 0
        if ok.any():
            t, c = Counter(on[ok].tolist()).most_common(1)[0]
            print(f"  {n:14s} t={t:4d}  {c}/{ok.sum()} = {c/ok.sum()*100:.0f}%")


if __name__ == "__main__":
    main()
