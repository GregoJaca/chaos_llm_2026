"""Summarize radius-calibration sweeps (mode/r* directories with softloop.npz)."""
import glob
import os
import sys
import json

import numpy as np


def window_diverged(flips_dir, win=50, need=25):
    """flips_dir: [steps] bool/int of token mismatch vs reference."""
    if flips_dir.size == 0:
        return False, None
    if flips_dir.sum() == 0:
        return False, None
    c = np.concatenate([[0], np.cumsum(flips_dir)])
    if len(flips_dir) < win:
        ok = flips_dir.sum() >= min(need, max(1, int(0.5 * len(flips_dir))))
        return bool(ok), (int(np.argmax(flips_dir)) if ok else None)
    for s in range(0, len(flips_dir) - win + 1):
        if c[s + win] - c[s] >= need:
            return True, int(np.argmax(flips_dir[s:s + win])) + s
    return False, None


def summarize_dir(d):
    try:
        meta = json.load(open(os.path.join(d, "meta.json")))
    except Exception:
        meta = {}
    z = np.load(os.path.join(d, "softloop.npz"), allow_pickle=True)
    flips = z["flips"] if "flips" in z.files else None
    dh = z["dh_read"] if "dh_read" in z.files else None
    K, T = flips.shape if flips is not None else dh.shape
    # flips[k,t] means row k+1 top1 != ref row top1 at step t (all modes)
    any_frac = float((flips.sum(axis=1) > 0).mean()) if flips is not None else np.nan
    win_frac = float(np.mean([window_diverged(flips[k].astype(bool))[0] for k in range(K)])) if flips is not None else np.nan
    firsts = [int(np.argmax(flips[k])) for k in range(K) if flips[k].sum() > 0] if flips is not None else []
    med_first = float(np.median(firsts)) if firsts else np.nan
    # response at selected times
    def dh_at(ts):
        if dh is None:
            return [np.nan] * len(ts)
        out = []
        for t in ts:
            tt = min(t, dh.shape[1] - 1)
            out.append((float(np.median(dh[:, tt])), float(dh[:, tt].max())))
        return out
    m = float(np.median(z["m_ref"])) if "m_ref" in z.files else np.nan
    H = float(np.median(z["ent_ref"])) if "ent_ref" in z.files else np.nan
    return dict(r=meta.get("r"), mode=meta.get("mode"), K=K, T=T,
                any_frac=any_frac, win_frac=win_frac, med_first=med_first,
                flips_mean=float(flips.sum(axis=1).mean()) if flips is not None else np.nan,
                med_m=m, med_H=H,
                dh1=dh_at([0])[0], dh10=dh_at([10])[0], dh50=dh_at([50])[0],
                dh100=dh_at([100])[0], dh_last=dh_at([T - 1])[0],
                meta=meta)


def main():
    roots = sys.argv[1:]
    rows = []
    for root in roots:
        paths = sorted(glob.glob(os.path.join(root, "**", "softloop.npz"), recursive=True))
        seen = set()
        for p in paths:
            d = os.path.dirname(p)
            if d in seen:
                continue
            seen.add(d)
            rows.append(summarize_dir(d))
    # sort by mode then r
    def key(row):
        d = row["meta"]
        m = str(row["mode"])
        r = row["r"] if row["r"] is not None else d.get("r", 0)
        return (m, float(r), d.get("out", ""))
    rows.sort(key=key)
    print(f"{'mode':10s} {'r':>8s} {'K':>3s} {'divAny':>7s} {'divWin':>7s} {'medT':>7s} "
          f"{'flips':>7s} {'medm':>6s} {'medH':>6s} "
          f"{'dh1(med/max)':>17s} {'dh10':>15s} {'dh50':>15s} {'dh100':>15s} {'dhend':>15s}")
    for row in rows:
        def pair(x):
            return f"{x[0]:.3g}/{x[1]:.3g}"
        print(f"{str(row['mode']):10s} {float(row['r'] if row['r'] is not None else 0):8.4g} {row['K']:3d} "
              f"{row['any_frac']:7.2f} {row['win_frac']:7.2f} {row['med_first']:7.0f} "
              f"{row['flips_mean']:7.1f} {row['med_m']:6.2f} {row['med_H']:6.2f} "
              f"{pair(row['dh1']):>17s} {pair(row['dh10']):>15s} {pair(row['dh50']):>15s} "
              f"{pair(row['dh100']):>15s} {pair(row['dh_last']):>15s}")


if __name__ == "__main__":
    main()
