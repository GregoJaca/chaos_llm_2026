"""Extract tidy per-run metrics from all looped-model softloop.npz outputs.

Usage: python scripts/looped/analyze_all.py --runs-root results/looped --out results/looped/analysis
Writes runs.csv, pass_layers.csv, ref_dynamics.csv and summary JSON tables.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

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
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den) & (den > eps)
    if not ok.any():
        return np.nan
    return float(np.median(num[ok] / den[ok]))


def classify(rel):
    """Return (phase, prompt_idx) from relative path under runs_root."""
    parts = rel.replace("\\", "/").split("/")
    phase = "other"
    if "/sweep_lh/" in rel.replace("\\", "/"):
        phase = "calib_lh"
    elif "/sweep/" in rel.replace("\\", "/"):
        phase = "calib"
    elif "/rsweep/" in rel.replace("\\", "/"):
        phase = "rsweep"
    elif "/rand_smoke/" in rel.replace("\\", "/") or "/smoke/" in rel.replace("\\", "/"):
        phase = "smoke"
    elif "/rand/" in rel.replace("\\", "/") and "/main/" in rel.replace("\\", "/"):
        phase = "main_rand"
    elif "/main/" in rel.replace("\\", "/"):
        phase = "main"
    elif "/sweep_lh/" in rel.replace("\\", "/"):
        phase = "calib_lh"
    m = re.search(r"/p(\d+)/", rel.replace("\\", "/"))
    pi = int(m.group(1)) if m else 0
    return phase, pi


def analyze_one(path, runs_root):
    d = os.path.dirname(path)
    rel = os.path.relpath(d, runs_root).replace("\\", "/")
    tag = rel.split("/")[0]
    phase, pi = classify(rel)
    meta = {}
    mp = os.path.join(d, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    z = np.load(path, allow_pickle=True)
    fl = np.asarray(z["flips"]) if "flips" in z.files else None
    dh = np.asarray(z["dh_read"]) if "dh_read" in z.files else None
    K, T = dh.shape
    R = int(z["R"]) if "R" in z.files else int(meta.get("R", 0))
    layers = z["layers"].tolist() if "layers" in z.files else []
    hn = np.asarray(z["hn_read"], float) if "hn_read" in z.files else np.full(T, np.nan)
    hn_med = float(np.median(hn[np.isfinite(hn)])) if np.isfinite(hn).any() else np.nan
    row = dict(
        tag=tag, phase=phase, prompt_idx=pi, mode=meta.get("mode", ""),
        R=R, r=float(meta.get("r", z["r"] if "r" in z.files else np.nan)),
        K=K, T=T, dtype=meta.get("dtype", ""), family=meta.get("family", ""),
        random_init=bool(meta.get("random_init", False)),
        steps_meta=meta.get("steps", T), dirs_meta=meta.get("dirs", K),
        wall_s=meta.get("wall_s", np.nan),
        hn_med=hn_med, hn_t0=float(hn[0]) if len(hn) else np.nan,
        emb0_norm=float(np.linalg.norm(z["e_ref"][0])) if "e_ref" in z.files else np.nan,
        n_layers_meta=meta.get("n_layers", 0),
    )
    # row-level documented quantities
    if fl is not None:
        any_rows = fl.sum(1) > 0
        wins = np.array([window_diverged(fl[k]) for k in range(K)])
        firsts = [int(np.argmax(fl[k])) for k in range(K) if any_rows[k]]
        lastflip = [int(len(fl[k]) - 1 - np.argmax(fl[k][::-1])) for k in range(K) if any_rows[k]]
        row.update(
            any_frac=float(any_rows.mean()),
            win_frac=float(wins.mean()),
            flips_mean=float(fl.sum(1).mean()),
            flips_med=float(np.median(fl.sum(1))),
            med_first=float(np.median(firsts)) if firsts else np.nan,
            q25_first=float(np.percentile(firsts, 25)) if firsts else np.nan,
            q75_first=float(np.percentile(firsts, 75)) if firsts else np.nan,
            med_first_div=float(np.median(firsts)) if firsts else np.nan,
            med_lastflip=float(np.median(lastflip)) if lastflip else np.nan,
            flip_frac_t_end=float(fl[:, -1].mean()),
            flip_frac_t_mean=float(fl.mean()),
        )
    # response at selected times
    def dh_med(t):
        t = int(min(t, T - 1))
        return float(np.median(dh[:, t]))

    def dh_mean(t):
        t = int(min(t, T - 1))
        return float(np.mean(dh[:, t]))

    def dh_max(t):
        t = int(min(t, T - 1))
        return float(dh[:, t].max())

    for name, t in [("t0", 0), ("t1", 1), ("t2", 2), ("t5", 5), ("t10", 10),
                    ("t20", 20), ("t50", 50), ("t100", 100), ("t200", 200),
                    ("tend", T - 1)]:
        row[f"dh_{name}"] = dh_med(t)
        row[f"dhm_{name}"] = dh_mean(t)
        row[f"dhmax_{name}"] = dh_max(t)
    row["dh_peak_med"] = float(np.median(dh.max(axis=1)))
    row["amp_end0"] = row["dh_tend"] / max(row["dh_t0"], 1e-12)
    row["amp_end1"] = row["dh_tend"] / max(row["dh_t1"], 1e-12)
    row["amp_norm0"] = row["dh_t0"] / max(hn_med, 1e-12)
    row["amp_norm_end"] = row["dh_tend"] / max(hn_med, 1e-12)
    row["dh_rel_peak"] = row["dh_peak_med"] / max(hn_med, 1e-12)
    # reference token stats
    if "top1_ref" in z.files:
        tr = np.asarray(z["top1_ref"])
        row["uniq_top1"] = int(len(np.unique(tr)))
        row["uniq_frac"] = float(len(np.unique(tr)) / max(len(tr), 1))
        row["top1_ref_0"] = int(tr[0])
        row["top1_ref_last"] = int(tr[-1])
    for k in ("m_ref", "ent_ref"):
        if k in z.files:
            a = np.asarray(z[k], float)
            row[f"{k}_med"] = float(np.nanmedian(a))
            row[f"{k}_mean"] = float(np.nanmean(a))
            row[f"{k}_last"] = float(a[-1])
            row[f"{k}_t0"] = float(a[0])
            if k == "m_ref":
                row["m_ref_q10"] = float(np.nanpercentile(a, 10))
                row["m_ref_frac_lt1"] = float(np.nanmean(a < 1.0))
    # CRN check: fed token identical across rows?
    if "fed_ids" in z.files and meta.get("mode") == "crn":
        fids = np.asarray(z["fed_ids"])
        row["crn_fed_equal_frac"] = float(np.mean(np.all(fids == fids[0:1], axis=0)))
    # pass-resolved dh_pass[K,R,T]
    if "dh_pass" in z.files and z["dh_pass"].size > 0:
        dp = np.asarray(z["dh_pass"], float)  # [K,R,T]
        if dp.ndim == 3:
            for p in range(min(R, dp.shape[1])):
                row[f"pass_t0_p{p}"] = float(np.median(dp[:, p, 0]))
                row[f"pass_tend_p{p}"] = float(np.median(dp[:, p, -1]))
                row[f"passmax_t0_p{p}"] = float(dp[:, p, 0].max())
            for p in range(min(R, dp.shape[1]) - 1):
                row[f"passgrow_t0_p{p}"] = med_ratio(dp[:, p + 1, 0], dp[:, p, 0])
                row[f"passgrow_tend_p{p}"] = med_ratio(dp[:, p + 1, -1], dp[:, p, -1])
            # per-token sequence of pass growth: average over tokens of log growth
            gs = []
            for p in range(dp.shape[1] - 1):
                r = med_ratio(dp[:, p + 1, 1], dp[:, p, 1]) if T > 1 else np.nan
                gs.append(r)
            row["passgrow_t1_mean"] = float(np.nanmean(gs)) if len(gs) else np.nan
    # saved reference states dynamics
    if "h_ref_pass" in z.files:
        hp = z["h_ref_pass"].astype(np.float32)  # [R,T,D]
        hn_p = np.linalg.norm(hp, axis=-1)
        for p in range(hp.shape[0]):
            row[f"hrefpass_norm_p{p}"] = float(np.median(hn_p[p]))
        # within-token consecutive pass relative distance
        succ = []
        for p in range(hp.shape[0] - 1):
            dd = np.linalg.norm(hp[p + 1] - hp[p], axis=-1) / np.maximum(hn_p[p], 1e-9)
            succ.append(float(np.median(dd)))
            row[f"hrefpass_succ_rel_p{p}"] = succ[-1]
        a, b = hp[0], hp[-1]
        cos = np.sum(a * b, -1) / np.maximum(
            np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)
        row["hrefpass_cos_firstlast"] = float(np.median(cos))
        if T > 1:
            dt = np.linalg.norm(hp[-1, 1:] - hp[-1, :-1], axis=-1) / np.maximum(
                hn_p[-1, :-1], 1e-9)
            row["hrefpass_token_step_rel"] = float(np.median(dt))
    if "h_ref_read" in z.files:
        hr = z["h_ref_read"].astype(np.float32)
        nrm = np.linalg.norm(hr, axis=-1)
        row["hrefread_norm_med"] = float(np.median(nrm))
        if T > 1:
            dd = np.linalg.norm(hr[1:] - hr[:-1], axis=-1) / np.maximum(nrm[:-1], 1e-9)
            row["hrefread_step_rel"] = float(np.median(dd))
            row["hrefread_step_rel_t0"] = float(dd[0])
    return row, z, meta, layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="results/looped")
    ap.add_argument("--out", default="results/looped/analysis")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.runs_root, "**", "softloop.npz"), recursive=True))
    rows = []
    pass_rows = []
    for p in paths:
        try:
            row, z, meta, layers = analyze_one(p, args.runs_root)
        except Exception as e:
            print("ERR", p, repr(e))
            continue
        rows.append(row)
        rel = os.path.relpath(os.path.dirname(p), args.runs_root).replace("\\", "/")
        # pass/layer long format from dh_lp
        if "dh_lp" in z.files and z["dh_lp"].size > 0 and len(layers) > 0:
            dl = z["dh_lp"]  # [K,nl,R,T]
            nl = dl.shape[1]
            for li in range(nl):
                l = int(layers[li]) if li < len(layers) else li
                for pp in range(dl.shape[2]):
                    v0 = dl[:, li, pp, 0]
                    if not np.isfinite(v0).any():
                        continue
                    pass_rows.append(dict(
                        rel=rel, tag=row["tag"], phase=row["phase"], prompt_idx=row["prompt_idx"],
                        mode=row["mode"], R=row["R"], r=row["r"], K=row["K"], T=row["T"],
                        layer=l, pass_idx=pp,
                        dh_med_t0=float(np.nanmedian(v0)),
                        dh_max_t0=float(np.nanmax(v0)),
                        dh_med_t10=float(np.nanmedian(dl[:, li, pp, min(10, dl.shape[3] - 1)])),
                        dh_med_tend=float(np.nanmedian(dl[:, li, pp, -1])),
                        hn_t0=float(np.nanmedian(z["hn_lp"][li, pp, 0])) if "hn_lp" in z.files else np.nan,
                    ))
    # write runs.csv
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    if pass_rows:
        with open(os.path.join(args.out, "pass_layers.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pass_rows[0].keys()))
            w.writeheader()
            w.writerows(pass_rows)
    print(f"wrote {len(rows)} runs, {len(pass_rows)} pass-layer rows to {args.out}")
    # compact summary for main phase
    for phase in ("main", "main_rand", "rsweep", "calib", "calib_lh"):
        rr = [r for r in rows if r["phase"] == phase]
        if not rr:
            continue
        print(f"\n=== phase {phase}: {len(rr)} runs")
        for r in sorted(rr, key=lambda x: (x["tag"], x["mode"], x["prompt_idx"], x["R"])):
            print(f"  {r['tag']:18s} p{r['prompt_idx']} {r['mode']:6s} R={r['R']:2d} r={r['r']:6g} "
                  f"K={r['K']:2d} T={r['T']:3d} any={r.get('any_frac', np.nan):.2f} "
                  f"win={r.get('win_frac', np.nan):.2f} medT={r.get('med_first', np.nan):5.0f} "
                  f"dh0={r.get('dh_t0', np.nan):7.2f} dhend={r.get('dh_tend', np.nan):7.2f} "
                  f"amp={r.get('amp_end0', np.nan):6.2f} uniq={r.get('uniq_top1', 0)}")


if __name__ == "__main__":
    main()
