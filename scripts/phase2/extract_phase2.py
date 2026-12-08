"""Extract compact per-run summaries from the phase-2 / rsweep / long2 campaigns.

Runs on the GPU hosts (numpy only).  Writes, under results/phase2_summary/:
    <host>.npz    arrays keyed "<runid>|<field>" and "<pairid>|<field>"
    <host>.json   run/pair metadata

Per run
    onset, sustained, first, ham : per-direction divergence times / Hamming
    m_onset                      : reference margin at each direction's onset
    neqfrac                      : fraction of directions differing, per step
    a_med, a_lo, a_hi             : ||dh_t||/||dh_1|| median/IQR, last layer
    a_layers                     : same median, every saved layer
    a_end                        : per-direction end-of-run response (last layer)

Per pair (loop+replay_loop, loop+replay_ar, ar+replay_ar)
    lr_med, lr_lo, lr_hi          : median/IQR of log(a_first/a_second)
    fit_L, fit_tau, fit_r2       : L_inf (1-exp(-t/tau)) saturation fit
    lr_end                       : per-direction end value
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _rel(*p):
    return os.path.join(ROOT, *p)


def div_stats(tr, sustain=50, frac=0.5):
    """Same definition as analysis_update/horizon.py."""
    B, T = tr.shape
    first = np.full(B - 1, -1, dtype=np.int32)
    sus = np.full(B - 1, -1, dtype=np.int32)
    ham = np.zeros(B - 1)
    for k in range(1, B):
        neq = tr[k] != tr[0]
        ham[k - 1] = neq.mean()
        idx = np.nonzero(neq)[0]
        if idx.size:
            first[k - 1] = int(idx[0])
        w = np.convolve(neq.astype(np.int16), np.ones(sustain, np.int16), "valid")
        hit = np.nonzero(w >= frac * sustain)[0]
        if hit.size:
            sus[k - 1] = int(hit[0])
    return dict(first=first, sustained=sus, ham=ham)


def parse_run(relpath):
    """Parse a run directory relative to a results root."""
    parts = relpath.replace("\\", "/").split("/")
    root = parts[0]
    rest = parts[1:]
    if not rest:
        return None
    model = rest[0]
    d = dict(root=root, model=model, prompt=1, kind=None, temp=1.0, mult=1,
             long=0, chunk=1, path=None)
    toks = rest[1:]
    i = 0
    if i < len(toks) and toks[i].startswith("p") and toks[i][1:].isdigit():
        d["prompt"] = int(toks[i][1:]); i += 1
    while i < len(toks):
        t = toks[i]
        if t.startswith("T") and not t.startswith("TF"):
            try:
                d["temp"] = float(t[1:])
            except ValueError:
                pass
            i += 1
        elif t == "TF":
            d["kind"] = "tf"; i += 1
        elif t in ("argmax", "loop", "replay", "replay_loop", "replay_ar", "crn"):
            d["kind"] = {"argmax": "ar", "replay": "replay_ar"}.get(t, t)
            i += 1
        elif t.startswith("m") and t[1:].replace(".", "", 1).isdigit():
            d["mult"] = float(t[1:]); i += 1
        elif t == "long3000":
            d["long"] = 3000; i += 1
        elif t == "k512":
            d["extra"] = "k512"; i += 1
        elif t.startswith("k") and t[1:].isdigit():
            d["chunk"] = int(t[1:]); i += 1
        else:
            i += 1
    if d["kind"] is None:
        return None
    return d


def scan():
    runs = []
    roots = ["results/phase2", "results/rsweep", "results/long2"]
    for root in roots:
        base = _rel(root)
        if not os.path.isdir(base):
            continue
        for npz in glob.glob(os.path.join(base, "**", "softloop.npz"), recursive=True):
            rel = os.path.relpath(os.path.dirname(npz), _rel("results"))
            d = parse_run(rel)
            if d is None:
                continue
            d["path"] = npz
            d["source"] = "softloop"
            runs.append(d)
        for npz in glob.glob(os.path.join(base, "**", "a1.npz"), recursive=True):
            rel = os.path.relpath(os.path.dirname(npz), _rel("results"))
            d = parse_run(rel)
            if d is None:
                continue
            d["path"] = npz
            d["source"] = "a1"
            runs.append(d)
    return runs


def run_id(d):
    extra = d.get("extra", "")
    return "|".join([d["root"], d["model"], "p%d" % d["prompt"], d["kind"],
                     "m%d" % d["mult"], "T%g" % d["temp"],
                     "L%d" % d["long"], extra, "c%d" % d["chunk"]]).replace("||", "|")


def load_meta(path):
    p = os.path.join(os.path.dirname(path), "meta.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    return {}


def norm_curve(dh):
    """(K, T) response normalised at t=1, per direction."""
    a = np.asarray(dh, dtype=np.float64)
    ref = np.where(np.abs(a[:, 1]) > 0, a[:, 1], np.nan)
    with np.errstate(all="ignore"):
        return a / ref[:, None]


def band(x):
    with np.errstate(all="ignore"):
        return (np.nanmedian(x, 0), np.nanpercentile(x, 25, 0),
                np.nanpercentile(x, 75, 0))


def extract_run(d):
    z = np.load(d["path"], allow_pickle=True)
    out = {}
    meta = load_meta(d["path"])
    info = dict(root=d["root"], model=d["model"], prompt=d["prompt"],
                kind=d["kind"], temp=d["temp"], mult=d["mult"], long=d["long"],
                chunk=d["chunk"], source=d["source"], path=d["path"],
                steps=int(meta.get("steps", 0)), K=int(meta.get("dirs", 0)),
                r=float(meta.get("r", 0.0)), seed=int(meta.get("seed", -1)),
                layers=list(meta.get("layers", [])))
    if d["source"] == "softloop":
        dh = z["dh"].astype(np.float32)          # (K, NL, T)
        tr = z["top1_rows"] if "top1_rows" in z.files else None
        if tr is not None and tr.shape[0] > 1:
            st = div_stats(tr)
            out["first"] = st["first"]; out["sustained"] = st["sustained"]
            out["ham"] = st["ham"]
            out["onset"] = np.where(st["sustained"] >= 0, st["first"], -1)
            out["neqfrac"] = (tr[1:] != tr[0]).mean(0).astype(np.float32)
            if "m_ref" in z.files:
                m = z["m_ref"].astype(np.float32)
                on = out["onset"]
                mo = np.full(len(on), np.nan, np.float32)
                ok = (on >= 0) & (on < len(m))
                mo[ok] = m[on[ok]]
                out["m_onset"] = mo
                out["m_ref"] = m
        if "e_ref" in z.files:
            e = z["e_ref"]
            step = max(1, len(e) // 64)
            out["e_fp"] = np.asarray(e[::step][:64], dtype=np.float32)
        nl = dh.shape[1]
        info["K"] = int(dh.shape[0]); info["steps"] = int(dh.shape[2])
        info["layers"] = info["layers"] or list(range(nl))
        a = norm_curve(dh[:, -1, :])
        med, lo, hi = band(a)
        out["a_med"] = med.astype(np.float32)
        out["a_lo"] = lo.astype(np.float32)
        out["a_hi"] = hi.astype(np.float32)
        out["a_layers"] = band(dh.astype(np.float64))[0].astype(np.float32)
        out["a_end"] = a[:, -1].astype(np.float32)
        # per-direction curve, every 8th step starting at t=1: enough for paired
        # ratio fits.  a(1)=1 for every direction by construction, so the log
        # ratio starts at exactly 0 (the paper figures start at 10^0).
        out["a_dir"] = a[:, 1::8].astype(np.float32)
        info["stride"] = 8
        info["t0"] = 1
    else:
        dhn = z["dh_norm"]                       # (R, K, NL, T)
        dh = dhn[0].astype(np.float32)
        info["K"] = int(dh.shape[0]); info["steps"] = int(dh.shape[2])
        info["layers"] = [int(x) for x in np.asarray(z["layers"]).astype(int)]
        info["r"] = float(np.asarray(z["radii"]).reshape(-1)[0])
        a = norm_curve(dh[:, -1, :])
        med, lo, hi = band(a)
        out["a_med"] = med.astype(np.float32)
        out["a_lo"] = lo.astype(np.float32)
        out["a_hi"] = hi.astype(np.float32)
        out["a_layers"] = band(dh.astype(np.float64))[0].astype(np.float32)
        out["a_end"] = a[:, -1].astype(np.float32)
        if "margins" in z.files:
            out["m_ref"] = z["margins"].astype(np.float32)
        if "pred_T" in z.files:
            out["pred_T"] = np.asarray(z["pred_T"], dtype=np.int32).reshape(-1)
    return out, info


def fp_match(fa, fb):
    if fa is None or fb is None:
        return False
    n = min(len(fa), len(fb))
    if n == 0:
        return False
    return float(np.median(np.abs(fa[:n] - fb[:n]))) < 1e-4


def sat(tt, L, tau):
    return L * (1.0 - np.exp(-tt / tau))


def fit_sat(t, y):
    from scipy.optimize import curve_fit
    sel = (t >= 1) & np.isfinite(y)
    if sel.sum() < 10:
        return np.nan, np.nan, np.nan
    try:
        popt, _ = curve_fit(sat, t[sel], y[sel],
                           p0=[max(float(y[sel][-1]), 0.5), 50.0],
                           bounds=([0.0, 0.5], [60.0, 1e5]), maxfev=40000)
        pred = sat(t[sel], *popt)
        ss = float(np.sum((y[sel] - y[sel].mean()) ** 2))
        r2 = 1 - float(np.sum((y[sel] - pred) ** 2)) / ss if ss > 0 else np.nan
        return float(popt[0]), float(popt[1]), r2
    except Exception:
        return np.nan, np.nan, np.nan


def extract_pair(ra, oa, rb, ob):
    """log(a_first/a_second) curve for two runs with matching reference orbit."""
    if "a_med" not in oa or "a_med" not in ob:
        return None
    paired = (ra["seed"] == rb["seed"])
    n = min(len(oa["a_end"]), len(ob["a_end"]))
    if n < 2:
        return None
    stride = int(ra.get("stride", 8))
    # per-direction end ratio, only meaningful when directions match
    lr_end = np.full(n, np.nan, np.float32)
    if paired:
        lr_end = (np.log(np.maximum(oa["a_end"][:n], 1e-30)) -
                  np.log(np.maximum(ob["a_end"][:n], 1e-30))).astype(np.float32)
    lr_med = lr_lo = lr_hi = None
    step, t0 = 1, 0
    if paired and "a_dir" in oa and "a_dir" in ob:
        na = min(oa["a_dir"].shape[0], ob["a_dir"].shape[0])
        T = min(oa["a_dir"].shape[1], ob["a_dir"].shape[1])
        with np.errstate(all="ignore"):
            lr = (np.log(np.maximum(oa["a_dir"][:na, :T], 1e-30)) -
                  np.log(np.maximum(ob["a_dir"][:na, :T], 1e-30)))
        lr_med, lr_lo, lr_hi = band(lr)
        step, t0 = stride, int(ra.get("t0", 1))
    if lr_med is None:
        lr_med = (np.log(np.maximum(oa["a_med"], 1e-30)) -
                  np.log(np.maximum(ob["a_med"], 1e-30))).astype(np.float32)
        lr_lo = lr_hi = np.full_like(lr_med, np.nan)
    lr_med = np.asarray(lr_med, np.float32)
    t = t0 + np.arange(len(lr_med)) * step
    L, tau, r2 = fit_sat(t, lr_med.astype(np.float64))
    return dict(paired=int(paired), n_dirs=int(n), seed_a=ra["seed"], seed_b=rb["seed"],
                K_a=ra["K"], K_b=rb["K"], model=ra["model"], prompt=ra["prompt"],
                temp=ra["temp"], mult=ra["mult"], long=ra["long"],
                kind_a=ra["kind"], kind_b=rb["kind"], stride=step, t0=t0,
                run_a=run_id(ra), run_b=run_id(rb)), dict(
        lr_med=lr_med, lr_lo=np.asarray(lr_lo, np.float32),
        lr_hi=np.asarray(lr_hi, np.float32), lr_end=lr_end,
        fit_L=np.float32(L), fit_tau=np.float32(tau), fit_r2=np.float32(r2),
        L_end=np.float32(np.nanmedian(lr_med[int(0.8 * len(lr_med)):])
                         if len(lr_med) else np.nan))


def main():
    host = os.environ.get("SUMMARY_HOST")
    if not host:
        try:
            host = os.uname().nodename
        except AttributeError:
            import platform
            host = platform.node()
    runs = scan()
    print("scanned", len(runs), "runs")
    arrs, metas = {}, {}
    # group by (model, prompt, kind, temp, mult, long, extra) for pairing
    groups = {}
    for d in runs:
        rid = run_id(d)
        if rid in metas:
            # two roots can produce the same id (e.g. loop from rsweep and long2);
            # disambiguate by root
            rid = rid + "@" + d["root"]
        try:
            out, info = extract_run(d)
        except Exception as exc:
            print("FAILED", d["path"], exc)
            continue
        metas[rid] = info
        for k, v in out.items():
            arrs[rid + "|" + k] = v
        key = (d["model"], d["prompt"], d["kind"], d["temp"], d["mult"], d["long"],
               d.get("extra", ""))
        groups.setdefault(key, []).append((rid, d, out, info))
        if len(metas) % 25 == 0:
            print("extracted", len(metas), flush=True)

    # ---- pairs -------------------------------------------------------------
    pair_specs = [("loop", "replay_loop", "loop_replay_loop"),
                  ("loop", "replay_ar", "loop_replay_ar"),
                  ("ar", "replay_ar", "ar_replay_ar")]
    npairs = 0
    for (model, prompt, kind, temp, mult, long, extra), members in list(groups.items()):
        for ka, kb, label in pair_specs:
            if kind != ka:
                continue
            others = [g for g in runs if g["model"] == model and g["prompt"] == prompt
                      and g["kind"] == kb and g["temp"] == temp and g["mult"] == mult
                      and g["long"] == long and g.get("extra", "") == extra]
            mine = [m for m in members if m[1]["kind"] == ka]
            for rid_a, da, oa, ia in mine:
                for db in others:
                    rid_b = run_id(db)
                    if rid_b not in metas:
                        continue
                    ob = {k[len(rid_b) + 1:]: arrs[k] for k in arrs
                          if k.startswith(rid_b + "|")}
                    ib = metas[rid_b]
                    ref_ok = fp_match(oa.get("e_fp"), ob.get("e_fp"))
                    # matched replays must feed the same reference orbit; the
                    # loop-vs-AR-replay comparison is deliberately unmatched.
                    if label in ("loop_replay_loop", "ar_replay_ar") and not ref_ok:
                        continue
                    res = extract_pair(ia, oa, ib, ob)
                    if res is None:
                        continue
                    pmeta, parr = res
                    pid = label + "|" + rid_a + ">" + rid_b
                    pmeta["pair"] = label
                    pmeta["ref_matched"] = int(ref_ok)
                    metas[pid] = pmeta
                    for k, v in parr.items():
                        arrs[pid + "|" + k] = v
                    npairs += 1
    print("pairs", npairs)

    outdir = _rel("results", "phase2_summary")
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, host + ".npz"), **arrs)
    def _plain(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)

    json.dump(metas, open(os.path.join(outdir, host + ".json"), "w"),
              indent=0, default=_plain)
    print("wrote", outdir, host, len(metas), "entries")


if __name__ == "__main__":
    main()
