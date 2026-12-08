"""Print and save the headline numbers behind the phase-2 figures."""
import json
import os

import numpy as np

from summary import MODELS, NAME, Summary, frac_diverged, fit_sat

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "analysis_phase2", "phase2_numbers.json")


def onset(D, tag, kind, prompt=1, temp=None, mult=1, long=0, extra=""):
    if temp is None:
        temp = 0.0 if kind == "ar" else 1.0
    a, _ = D.pooled("onset", model=tag, prompt=prompt, kind=kind, temp=temp,
                    mult=mult, long=long, extra=extra)
    return a


def _vals(D, ms, field):
    return np.array([float(D.arr(m, field)) for m in ms
                     if D.arr(m, field) is not None])


def pair_fit(D, label, **kw):
    ms = D.pairs(label=label, paired=1, **kw)
    if not ms:
        return None
    L = np.nanmedian(_vals(D, ms, "fit_L")) if len(ms) else np.nan
    tau = np.nanmedian(_vals(D, ms, "fit_tau")) if len(ms) else np.nan
    le = np.nanmedian(_vals(D, ms, "L_end")) if len(ms) else np.nan
    n = int(np.nansum([m.get("n_dirs", 0) for m in ms]))
    return dict(L_inf=float(L), tau=float(tau), L_end=float(le), n_dirs=n,
                n_pairs=len(ms))


def main():
    D = Summary()
    out = {}
    for m in MODELS:
        row = {}
        row["div_p1"] = {}
        for k in ("ar", "loop", "replay_loop", "replay_ar", "crn"):
            a = onset(D, m, k)
            if a is not None:
                ok = a[a >= 0]
                row["div_p1"][k] = dict(frac=frac_diverged(a), n=len(a),
                                       med_onset=float(np.median(ok)) if len(ok) else None)
        row["m1_matched"] = pair_fit(D, "loop_replay_loop", model=m, mult=1,
                                    prompt=1, temp=1.0, long=0)
        row["m4_matched"] = pair_fit(D, "loop_replay_loop", model=m, mult=4,
                                    prompt=1, temp=1.0, long=0)
        row["m4_ar_replay"] = pair_fit(D, "loop_replay_ar", model=m, mult=4,
                                      prompt=1, temp=1.0, long=0)
        row["m16_matched"] = pair_fit(D, "loop_replay_loop", model=m, mult=16,
                                     prompt=1, temp=1.0, long=0)
        row["mult_L_inf"] = {}
        for mm in (1, 2, 4, 8, 16):
            pf = pair_fit(D, "loop_replay_loop", model=m, mult=mm, prompt=1,
                          temp=1.0, long=0)
            if pf:
                row["mult_L_inf"][str(mm)] = pf["L_inf"]
        row["T_L_inf"] = {}
        for T in (0.35, 0.5, 1.0, 2.0):
            pf = pair_fit(D, "loop_replay_loop", model=m, mult=1, prompt=1,
                          temp=T, long=0)
            if pf:
                row["T_L_inf"][str(T)] = pf["L_inf"]
        row["prompt_L_inf"] = {}
        for p in range(1, 8):
            pf = pair_fit(D, "loop_replay_loop", model=m, mult=1, prompt=p,
                          temp=1.0, long=0)
            if pf:
                row["prompt_L_inf"][str(p)] = pf["L_inf"]
        pf = pair_fit(D, "loop_replay_loop", model=m, mult=1, prompt=1,
                      temp=1.0, long=3000)
        if pf:
            row["long3000"] = pf
        # 512-direction AR censoring
        chunks = sorted(D.runs(model=m, extra="k512", kind="ar"),
                        key=lambda x: x["chunk"])
        if chunks:
            ons = [np.asarray(D.arr(c, "onset")) for c in chunks
                   if D.arr(c, "onset") is not None]
            row["k512"] = dict(n_dirs_total=int(sum(len(o) for o in ons)),
                               frac=frac_diverged(np.concatenate(ons)) if ons else None)
        if row:
            out[NAME[m]] = row
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)

    # ---- compact print -----------------------------------------------------
    print("\n== divergence at prompt 1 (fraction / median onset) ==")
    for m in MODELS:
        row = out.get(NAME[m], {})
        d = row.get("div_p1", {})
        if not d:
            continue
        s = "  ".join("%s=%.2f%s" % (k, v["frac"],
                                    "" if v["med_onset"] is None else "/%d" % v["med_onset"])
                      for k, v in d.items())
        print("%-14s %s" % (NAME[m], s))

    print("\n== matched loop/replay saturation L_inf (tau) at m1 / m4 / m16 ==")
    for m in MODELS:
        row = out.get(NAME[m], {})
        def f(x):
            if not x or not np.isfinite(x["L_inf"]):
                return "--"
            tau = "%d" % x["tau"] if np.isfinite(x["tau"]) else "?"
            return "%.2f(%s)" % (x["L_inf"], tau)
        print("%-14s m1=%-10s m4=%-10s m16=%-10s  AR-orbit m4=%s" % (
            NAME[m], f(row.get("m1_matched")), f(row.get("m4_matched")),
            f(row.get("m16_matched")), f(row.get("m4_ar_replay"))))

    print("\n== L_inf vs r ==")
    for m in MODELS:
        d = out.get(NAME[m], {}).get("mult_L_inf", {})
        if d:
            print("%-14s %s" % (NAME[m], " ".join("m%s=%.2f" % (k, v) for k, v in d.items())))

    print("\n== L_inf vs T ==")
    for m in MODELS:
        d = out.get(NAME[m], {}).get("T_L_inf", {})
        if d:
            print("%-14s %s" % (NAME[m], " ".join("T%s=%.2f" % (k, v) for k, v in d.items())))

    print("\n== L_inf by prompt ==")
    for m in MODELS:
        d = out.get(NAME[m], {}).get("prompt_L_inf", {})
        if d:
            print("%-14s %s" % (NAME[m], " ".join("p%s=%.2f" % (k, v) for k, v in d.items())))

    print("\n== 3000-token fit ==")
    for m in MODELS:
        x = out.get(NAME[m], {}).get("long3000")
        if x:
            print("%-14s L_inf=%.2f tau=%d L_end=%.2f dirs=%d" % (
                NAME[m], x["L_inf"], x["tau"], x["L_end"], x["n_dirs"]))

    print("\n== k512 AR ==")
    for m in MODELS:
        x = out.get(NAME[m], {}).get("k512")
        if x:
            print("%-14s dirs=%d frac=%.2f" % (NAME[m], x["n_dirs_total"], x["frac"]))

    # ---- teacher-forced prediction of the first flip ----------------------
    import fig_predict
    print("\n== prediction of the first flip from the fixed-input pass ==")
    pred = {}
    for m in MODELS:
        a, p = fig_predict._pair_arrays(D, m)
        if a is None:
            continue
        ok = (a >= 0) & (p >= 0)
        if not ok.sum():
            continue
        err = np.abs(a[ok] - p[ok])
        rho = fig_predict._spearman(a[ok], p[ok])
        pred[NAME[m]] = dict(n=int(ok.sum()), exact=float((err == 0).mean()),
                             pm1=float((err <= 1).mean()), rho=rho,
                             med_err=float(np.median(err)))
        print("%-14s n=%-5d exact=%.2f  pm1=%.2f  rho=%.2f  med|err|=%d" % (
            NAME[m], ok.sum(), (err == 0).mean(), (err <= 1).mean(), rho,
            np.median(err)))
    out["_predict"] = pred
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
