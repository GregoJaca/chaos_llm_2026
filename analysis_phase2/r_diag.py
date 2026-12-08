"""Radius diagnostic: at which r does the AR / loop divergence land in a
usable window (onset after ~20-100, before ~3000-5000 tokens), and does any
run diverge at the very first token?

    python analysis_phase2/r_diag.py
"""
import numpy as np

from summary import MODELS, NAME, Summary


def onset(D, tag, kind, temp=None, mult=1, prompt=1, long=0):
    if temp is None:
        temp = 0.0 if kind == "ar" else 1.0
    a, _ = D.pooled("onset", model=tag, prompt=prompt, kind=kind, temp=temp,
                    mult=mult, long=long)
    return a


def first(D, tag, kind, temp=None, mult=1):
    if temp is None:
        temp = 0.0 if kind == "ar" else 1.0
    a, _ = D.pooled("first", model=tag, prompt=1, kind=kind, temp=temp, mult=mult,
                    long=0)
    return a


def stat(a):
    if a is None or len(a) == 0:
        return None
    ok = a[a >= 0]
    return dict(n=len(a), frac=float((a >= 0).mean()),
                med=float(np.median(ok)) if len(ok) else np.nan,
                p10=float(np.percentile(ok, 10)) if len(ok) else np.nan,
                p90=float(np.percentile(ok, 90)) if len(ok) else np.nan)


def main():
    D = Summary()
    print("r is r_cal * mult; r_cal is results/rsweep_r.txt\n")
    for kind, temp in [("ar", 0.0), ("loop", 1.0)]:
        print("== %s ==" % kind)
        print("%-14s %s" % ("model", "  ".join("%-18s" % ("m%d" % m)
                                              for m in (1, 2, 4, 8, 16))))
        for m in MODELS:
            cells = []
            for mm in (1, 2, 4, 8, 16):
                s = stat(onset(D, m, kind, temp, mm))
                cells.append("--" if not s else
                             "%.2f %4d [%4d,%5d]" % (s["frac"], s["med"], s["p10"], s["p90"]))
            print("%-14s %s" % (NAME[m], "  ".join("%-18s" % c for c in cells)))
        print()

    # first-token divergence anywhere
    print("== directions whose first differing token is t=0 (should be rare) ==")
    bad = 0
    tot = 0
    for m in MODELS:
        for kind, temp in [("ar", 0.0), ("loop", 1.0)]:
            for mm in (1, 4, 16):
                a = first(D, m, kind, temp, mm)
                if a is None:
                    continue
                tot += len(a)
                bad += int((a == 0).sum())
    print("t=0 flips: %d of %d directions (%.2f%%)" % (bad, tot, 100.0 * bad / max(tot, 1)))

    # usable window
    print("\n== first rung with 20 <= median onset <= 3000 and >=50% diverged ==")
    for m in MODELS:
        for kind, temp in [("ar", 0.0), ("loop", 1.0)]:
            pick = None
            for mm in (1, 2, 4, 8, 16):
                s = stat(onset(D, m, kind, temp, mm))
                if s and s["frac"] >= 0.5 and 20 <= s["med"] <= 3000:
                    pick = (mm, s)
                    break
            print("%-14s %-4s %s" % (NAME[m], kind,
                                    "no rung (frac/onset)" if not pick
                                    else "m%d: frac=%.2f median=%.0f" % (
                                        pick[0], pick[1]["frac"], pick[1]["med"])))


if __name__ == "__main__":
    main()
