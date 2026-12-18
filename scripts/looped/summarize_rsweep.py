"""Summarize R-sweeps (R*/mode dirs with softloop.npz): divergence, pass and layer growth.

Usage: python scripts/looped/summarize_rsweep.py ROOT [ROOT ...]
ROOT should contain R*/ar or R*/loop directories (or be searched recursively).
"""
import glob
import json
import os
import sys

import numpy as np


def window_diverged(f, win=50, need=25):
    f = np.asarray(f, dtype=bool)
    if f.size == 0 or not f.any():
        return False
    if f.size < win:
        return bool(f.sum() >= min(need, max(1, int(0.5 * f.size))))
    c = np.concatenate([[0], np.cumsum(f.astype(int))])
    return bool(np.any(c[win:] - c[:-win] >= need))


def med_ratio(num, den, eps=1e-9):
    ok = np.isfinite(num) & np.isfinite(den) & (den > eps)
    if not ok.any():
        return np.nan
    return float(np.median(num[ok] / den[ok]))


def analyze(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "softloop.npz"), allow_pickle=True)
    fl = z["flips"]
    dh = z["dh_read"]
    K, T = fl.shape
    R = int(z["R"])
    layers = z["layers"].tolist() if "layers" in z.files else []
    anyf = float((fl.sum(1) > 0).mean())
    winf = float(np.mean([window_diverged(fl[k]) for k in range(K)]))
    firsts = [int(np.argmax(fl[k])) for k in range(K) if fl[k].sum() > 0]
    medT = float(np.median(firsts)) if firsts else np.nan
    dh0 = float(np.median(dh[:, 0]))
    dh0max = float(dh[:, 0].max())
    dh10 = float(np.median(dh[:, min(10, T - 1)]))
    dhend = float(np.median(dh[:, -1]))
    # growth of median distance over time, normalised by initial median
    amp = dhend / max(dh0, 1e-12)
    # pass-resolved distances dh_pass[K,R,T]
    dp = z["dh_pass"] if "dh_pass" in z.files else None
    pass_med_t0 = []
    pass_growth_t0 = []
    pass_growth_med = []
    if dp is not None and dp.ndim == 3:
        for p in range(R):
            pass_med_t0.append(float(np.median(dp[:, p, 0])))
        for p in range(R - 1):
            pass_growth_t0.append(med_ratio(dp[:, p + 1, 0], dp[:, p, 0]))
            # median over tokens t of the per-token ratio(growth across pass p->p+1)
            g = []
            for t in range(T):
                r = med_ratio(dp[:, p + 1, t], dp[:, p, t])
                if np.isfinite(r):
                    g.append(r)
            pass_growth_med.append(float(np.median(g)) if g else np.nan)
    # within-token reference pass evolution from saved states
    ref_pass = {}
    if "h_ref_pass" in z.files:
        hp = z["h_ref_pass"].astype(np.float32)  # [R,T,D]
        hn = np.linalg.norm(hp, axis=-1)  # [R,T]
        ref_pass["norm_med"] = [float(np.median(hn[p])) for p in range(R)]
        # distance between consecutive passes at same token
        succ = []
        for p in range(R - 1):
            dd = np.linalg.norm(hp[p + 1] - hp[p], axis=-1)
            succ.append(float(np.median(dd / np.maximum(hn[p], 1e-9))))
        ref_pass["succ_rel"] = succ
        # cosine between first and last pass
        a = hp[0]
        b = hp[-1]
        cos = np.sum(a * b, -1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)
        ref_pass["cos_first_last"] = float(np.median(cos))
        # token-to-token change of last-pass state: ||h[R-1,t]-h[R-1,t-1]|| / ||h[R-1,t-1]||
        if T > 1:
            dt = np.linalg.norm(hp[-1, 1:] - hp[-1, :-1], axis=-1) / np.maximum(hn[-1, :-1], 1e-9)
            ref_pass["token_step_rel"] = float(np.median(dt))
    # layer-resolved at t=0: dh_lp[K,nl,R,T]
    layer_info = []
    if "dh_lp" in z.files and z["dh_lp"].size > 0:
        dl = z["dh_lp"]  # [K,nl,R,T]
        nl = dl.shape[1]
        for li in range(nl):
            # use pass 0 at t=0; if NaN fall back
            v = dl[:, li, 0, 0]
            if np.isfinite(v).any():
                layer_info.append((int(layers[li]) if li < len(layers) else li,
                                   float(np.median(v))))
        # growth from pas0 to last pass at t=0, summed if loop layer
        if R > 1:
            for li in range(nl):
                a0 = dl[:, li, 0, 0]
                aL = dl[:, li, -1, 0]
                if np.isfinite(a0).any() and np.isfinite(aL).any() and np.median(a0) > 0:
                    layer_info.append(("ratio_p0_last", int(layers[li]) if li < len(layers) else li,
                                       med_ratio(aL, a0)))
    return dict(meta=meta, R=R, K=K, T=T, any=anyf, win=winf, medT=medT,
                dh0=dh0, dh0max=dh0max, dh10=dh10, dhend=dhend, amp=amp,
                pass_med_t0=pass_med_t0, pass_growth_t0=pass_growth_t0,
                pass_growth_med=pass_growth_med, ref_pass=ref_pass,
                layer_info=layer_info, layers=layers)


def main():
    roots = sys.argv[1:]
    rows = []
    for root in roots:
        name = os.path.basename(os.path.abspath(root))
        if name in ("results", "looped"):
            name = os.path.basename(os.path.dirname(os.path.abspath(root)))
        for p in sorted(glob.glob(os.path.join(root, "**", "softloop.npz"), recursive=True)):
            d = os.path.dirname(p)
            try:
                r = analyze(d)
            except Exception as e:
                print("ERR", d, e)
                continue
            r["name"] = name
            r["dir"] = d
            rows.append(r)
    rows.sort(key=lambda x: (x["name"], str(x["meta"].get("mode")), x["R"]))
    for x in rows:
        m = x["meta"]
        print(f"{x['name']:16s} mode={m.get('mode'):4s} R={x['R']:2d} K={x['K']:2d} T={x['T']:3d} "
              f"any={x['any']:.2f} win={x['win']:.2f} medT={x['medT']:5.0f} "
              f"dh0={x['dh0']:7.2f}/{x['dh0max']:7.2f} dh10={x['dh10']:7.2f} dhend={x['dhend']:7.2f} amp={x['amp']:6.2f}")
        if x["pass_med_t0"]:
            print("    pass_med_t0:", [round(v, 3) for v in x["pass_med_t0"]],
                  "growth_t0:", [round(v, 3) for v in x["pass_growth_t0"]],
                  "growth_med:", [round(v, 3) for v in x["pass_growth_med"]])
        if x["ref_pass"]:
            print("    ref_pass:", {k: ([round(y, 3) for y in v] if isinstance(v, list) else round(v, 3))
                                     for k, v in x["ref_pass"].items()})
        if x["layer_info"]:
            print("    layers:", x["layers"], "dh_lp_t0:",
                  [(t[0], round(t[1], 2)) for t in x["layer_info"] if len(t) == 2])
            print("    ratio_p0_last:",
                  [(t[1], round(t[2], 2)) for t in x["layer_info"] if len(t) == 3])


if __name__ == "__main__":
    main()
