"""Generate the looped-LM recurrence-plot suite from saved reference states.

Reads every softloop.npz with h_ref_read / h_ref_pass / h_ref_layers, renders
binary, continuous, difference and cross RPs in the same style as
scripts/rp_generate_all.py, and writes a catalog + curated folders.

Usage:
  python scripts/looped/generate_rp_suite.py --runs-root results/looped \
      --out results/looped/rp_suite [--phases main,rsweep] [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys
import traceback
from multiprocessing import Pool

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(_REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "src"))

from chaos_llm.rp.metrics import (compare_rps, compute_rqa, detect_loop_onset,  # noqa: E402
                                  pairwise_distance, threshold_matrix)
from chaos_llm.rp.plotting import (save_binary_rp, save_continuous_rp,  # noqa: E402
                                   save_diff_rp)

RR = 0.03
THEILER = 1

PRETTY = {
    "ouro14_fp32": "Ouro-1.4B (FP32)",
    "ouro26_fp32": "Ouro-2.6B (FP32)",
    "huginn_fp32": "Huginn-0125 (FP32)",
    "sensenova_bf16": "SenseNova-Loop-9B (bf16)",
    "inkling_bf16": "Inkling-2-Mini (bf16)",
    "inkling_base_bf16": "Inkling-2-Mini-Base (bf16)",
}


def pretty(tag):
    return PRETTY.get(tag, tag)


def classify(rel):
    p = rel.replace("\\", "/")
    if "/sweep_lh/" in p:
        return "calib_lh"
    if "/sweep/" in p:
        return "calib"
    if "/rsweep/" in p:
        return "rsweep"
    if "/rand_smoke/" in p or "/smoke/" in p:
        return "smoke"
    if "/rand/" in p and "/main/" in p:
        return "main_rand"
    if "/main/" in p:
        return "main"
    return "other"


def phase_suffix(run):
    """Filename suffix that keeps runs with the same tag/mode distinct across phases."""
    ph = run["phase"]
    if ph == "main":
        return ""
    if ph == "main_rand":
        return "__rand"
    if ph == "rsweep":
        return f"__R{run['R']}"
    if ph in ("calib", "calib_lh"):
        rr = run.get("r")
        return f"__r{float(rr):g}" if rr is not None else "__rna"
    return "__" + ph


def make_rid(tag, pi, mode, phase, R, r=None):
    run = dict(phase=phase, R=R, r=r)
    return f"{tag}__p{pi}__{mode}" + phase_suffix(run)


def discover(runs_root, phases):
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_root, "**", "softloop.npz"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(path), runs_root).replace("\\", "/")
        phase = classify(rel)
        if phase not in phases:
            continue
        mp = os.path.join(os.path.dirname(path), "meta.json")
        meta = json.load(open(mp)) if os.path.exists(mp) else {}
        try:
            z = np.load(path, allow_pickle=True)
            if "h_ref_read" not in z.files:
                continue
            keys = set(z.files)
            runs.append(dict(
                path=path, rel=rel, tag=rel.split("/")[0], phase=phase,
                mode=meta.get("mode", ""), R=int(z["R"]) if "R" in z.files else int(meta.get("R", 1)),
                T=int(z["h_ref_read"].shape[0]), has_pass="h_ref_pass" in keys,
                has_layers="h_ref_layers" in keys, meta=meta,
                layers=z["layers"].tolist() if "layers" in keys else [],
                r=meta.get("r"),
            ))
        except Exception:
            continue
    return runs


def rp_metrics(R, rr=RR):
    q = compute_rqa(R, theiler=THEILER)
    return dict(rqa_rr=q["rr"], rqa_det=q["det"], rqa_lam=q["lam"], rqa_entr=q["entr"],
                rqa_l_mean=q["l_mean"], rqa_l_max=q["l_max"], rqa_tt=q["tt"], rqa_t2=q["t2"])


def event_overlay(R, times, out_path, title, subtitle, onset=None):
    """Binary RP with vertical/horizontal guides at first-flip times."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5.2, 5.2), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.87, bottom=0.12)
    ax = fig.add_subplot(111)
    n, m = R.shape
    ax.imshow(R.astype(np.uint8), cmap="binary", vmin=0, vmax=1, origin="lower",
              aspect="equal", extent=[0, m, 0, n], interpolation="nearest")
    for t in sorted(set(int(x) for x in times))[:24]:
        if 0 < t < min(n, m):
            ax.axvline(t, color="#dc2626", lw=0.7, alpha=0.55)
            ax.axhline(t, color="#dc2626", lw=0.7, alpha=0.55)
    if onset is not None and 0 < onset < min(n, m):
        ax.axvline(onset, color="#0b5cad", lw=1.4, ls="--", alpha=0.95)
        ax.axhline(onset, color="#0b5cad", lw=1.4, ls="--", alpha=0.95)
    ax.set_xlabel("Step j", fontsize=9.5, labelpad=4)
    ax.set_ylabel("Step i", fontsize=9.5, labelpad=4)
    ax.tick_params(labelsize=8.5)
    full = title if not subtitle else f"{title}\n{subtitle}"
    ml = max(len(title), len(subtitle))
    ax.set_title(full, fontsize=6.8 if ml > 68 else (7.6 if ml > 54 else 8.6), pad=7)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="white", pil_kwargs={"compress_level": 1})


def render_run(task):
    out_root = task["out_root"]
    path = task["path"]
    tag, mode, phase = task["tag"], task["mode"], task["phase"]
    pi = int(task["meta"].get("prompt_index", 0))
    rid = make_rid(tag, pi, mode, phase, task["R"], task.get("r"))
    cat = []
    try:
        z = np.load(path, allow_pickle=True)
        keys = set(z.files)
        hr = z["h_ref_read"].astype(np.float32) if "h_ref_read" in keys else None
        if hr is None or hr.shape[0] < 8:
            return cat
        T = hr.shape[0]
        ttl = pretty(tag)
        flips = z["flips"] if "flips" in keys else None
        top1 = z["top1_ref"] if "top1_ref" in keys else None
        loopinfo = detect_loop_onset(token_ids=top1) if top1 is not None else {"has_loop": False}
        firsts = []
        if flips is not None:
            for k in range(flips.shape[0]):
                if flips[k].sum() > 0:
                    firsts.append(int(np.argmax(flips[k])))
        med_first = int(np.median(firsts)) if firsts else None
        D = pairwise_distance(hr, metric="cosine")
        R, info = threshold_matrix(D, target_rr=RR, method="quantile", theiler=THEILER)
        m = rp_metrics(R)
        base = os.path.join(out_root, "01_reference_read", tag)
        sub = f"cosine | RR={RR:.2f} Theiler={THEILER} T={T} DET={m['rqa_det']:.2f} LAM={m['rqa_lam']:.2f}"
        save_binary_rp(R, os.path.join(base, f"{rid}__read_binary.png"),
                       title=f"{ttl} | {mode.upper()} | reference readout RP", subtitle=sub)
        save_continuous_rp(D, os.path.join(base, f"{rid}__read_continuous.png"),
                           title=f"{ttl} | {mode.upper()} | readout cosine distance",
                           subtitle=f"T={T}", cbar_label="cosine distance")
        # Euclidean contrast
        De = pairwise_distance(hr, metric="euclidean")
        Re, _ = threshold_matrix(De, target_rr=RR, method="quantile", theiler=THEILER)
        save_binary_rp(Re, os.path.join(out_root, "04_creative_comparisons", "euclidean_vs_cosine",
                                        f"{rid}__read_euclidean.png"),
                       title=f"{ttl} | {mode.upper()} | Euclidean RP", subtitle=f"RR={RR:.2f} T={T}")
        cmp = compare_rps(D, De, target_rr=RR, theiler=THEILER, metric="cosine")
        save_diff_rp(cmp["R_a"], cmp["R_b"],
                     os.path.join(out_root, "04_creative_comparisons", "euclidean_vs_cosine",
                                  f"{rid}__cos_vs_euc_diff.png"),
                     title=f"{ttl} | {mode.upper()} | cosine vs Euclidean RP",
                     subtitle=f"Jaccard={cmp['jaccard']:.2f}", label_a="cosine only",
                     label_b="euclidean only")
        # threshold sensitivity
        for rr in (0.01, 0.06, 0.10):
            Rx, _ = threshold_matrix(D, target_rr=rr, method="quantile", theiler=THEILER)
            save_binary_rp(Rx, os.path.join(out_root, "04_creative_comparisons", "threshold_sensitivity",
                                            f"{rid}__read_RR{int(rr*100):02d}.png"),
                           title=f"{ttl} | {mode.upper()} | readout RP",
                           subtitle=f"cosine RR={rr:.2f} Theiler={THEILER} T={T}")
        # event overlay
        if firsts or loopinfo.get("has_loop"):
            event_overlay(R, firsts,
                          os.path.join(out_root, "04_creative_comparisons", "token_events",
                                       f"{rid}__read_events.png"),
                          f"{ttl} | {mode.upper()} | readout RP with flips",
                          (f"median first flip t={med_first}" if med_first is not None else
                           "no perturbed-row flips") +
                          (f" | ref loop period={loopinfo.get('period')}" if loopinfo.get("has_loop") else ""),
                          onset=med_first)
        cat.append(dict(run=rid, phase=phase, tag=tag, mode=mode, prompt_idx=pi, R=task["R"], r=task.get("r", ""),
                        kind="read", layer="", pass_idx="", rr=RR, **m,
                        loop_detected=int(bool(loopinfo.get("has_loop"))),
                        loop_period=loopinfo.get("period") or "",
                        loop_onset=loopinfo.get("onset_idx") if loopinfo.get("onset_idx") is not None else "",
                        med_first_flip=med_first if med_first is not None else ""))
        # ---------- pass axis ----------
        if "h_ref_pass" in keys:
            hp = z["h_ref_pass"].astype(np.float32)
            npass = hp.shape[0]
            Dp = []
            for p in range(npass):
                if not np.isfinite(hp[p]).all() or np.abs(hp[p]).sum() == 0:
                    Dp.append(None)
                    continue
                Dpp = pairwise_distance(hp[p], metric="cosine")
                Dp.append(Dpp)
                Rp, _ = threshold_matrix(Dpp, target_rr=RR, method="quantile", theiler=THEILER)
                mp = rp_metrics(Rp)
                save_binary_rp(Rp, os.path.join(out_root, "02_pass_axis", tag,
                                                f"{rid}__pass{p}_binary.png"),
                               title=f"{ttl} | {mode.upper()} | loop-pass {p} boundary RP",
                               subtitle=f"cosine RR={RR:.2f} T={T} DET={mp['rqa_det']:.2f}")
                cat.append(dict(run=rid, phase=phase, tag=tag, mode=mode, prompt_idx=pi, R=task["R"], r=task.get("r", ""),
                                kind="pass", layer="", pass_idx=p, rr=RR, **mp))
            valid = [i for i, d in enumerate(Dp) if d is not None]
            for a, b in zip(valid[:-1], valid[1:]):
                if Dp[a] is None or Dp[b] is None:
                    continue
                c = compare_rps(Dp[a], Dp[b], target_rr=RR, theiler=THEILER, X_a=hp[a], X_b=hp[b])
                save_diff_rp(c["R_a"], c["R_b"],
                             os.path.join(out_root, "02_pass_axis", tag,
                                          f"{rid}__pass{a}_vs_pass{b}_diff.png"),
                             title=f"{ttl} | {mode.upper()} | pass {a} vs pass {b}",
                             subtitle=f"Jaccard={c['jaccard']:.2f}", label_a=f"pass {a} only",
                             label_b=f"pass {b} only")
            if len(valid) >= 2:
                a, b = valid[0], valid[-1]
                c = compare_rps(Dp[a], Dp[b], target_rr=RR, theiler=THEILER, X_a=hp[a], X_b=hp[b])
                save_diff_rp(c["R_a"], c["R_b"],
                             os.path.join(out_root, "02_pass_axis", tag,
                                          f"{rid}__pass{a}_vs_pass{b}_firstlast_diff.png"),
                             title=f"{ttl} | {mode.upper()} | first vs last pass RP",
                             subtitle=f"Jaccard={c['jaccard']:.2f}", label_a=f"pass {a} only",
                             label_b=f"pass {b} only")
                save_binary_rp(c["R_crp"],
                               os.path.join(out_root, "02_pass_axis", tag,
                                            f"{rid}__pass{a}_vs_pass{b}_crp.png"),
                               title=f"{ttl} | {mode.upper()} | pass CRP",
                               subtitle=f"pass {a} rows vs pass {b} rows, sync={c['crp_diag_sync_frac']:.2f}",
                               xlabel=f"pass {b} step j", ylabel=f"pass {a} step i")
        # ---------- layer axis ----------
        if "h_ref_layers" in keys:
            hl = z["h_ref_layers"].astype(np.float32)
            nl = hl.shape[0]
            layers = task.get("layers") or list(range(nl))
            Dl = []
            for li in range(nl):
                if not np.isfinite(hl[li]).all() or np.abs(hl[li]).sum() == 0:
                    Dl.append(None)
                    continue
                Dll = pairwise_distance(hl[li], metric="cosine")
                Dl.append(Dll)
                Rl, _ = threshold_matrix(Dll, target_rr=RR, method="quantile", theiler=THEILER)
                ml = rp_metrics(Rl)
                lname = int(layers[li]) if li < len(layers) else li
                save_binary_rp(Rl, os.path.join(out_root, "03_layer_axis", tag,
                                                f"{rid}__layer{lname}_binary.png"),
                               title=f"{ttl} | {mode.upper()} | layer {lname} RP",
                               subtitle=f"cosine RR={RR:.2f} T={T} DET={ml['rqa_det']:.2f}")
                cat.append(dict(run=rid, phase=phase, tag=tag, mode=mode, prompt_idx=pi,
                                R=task["R"], r=task.get("r", ""), kind="layer", layer=lname, pass_idx="", rr=RR, **ml))
            valid = [i for i, d in enumerate(Dl) if d is not None]
            for a, b in zip(valid[:-1], valid[1:]):
                c = compare_rps(Dl[a], Dl[b], target_rr=RR, theiler=THEILER, X_a=hl[a], X_b=hl[b])
                la = int(layers[a]) if a < len(layers) else a
                lb = int(layers[b]) if b < len(layers) else b
                save_diff_rp(c["R_a"], c["R_b"],
                             os.path.join(out_root, "04_creative_comparisons", "layer_adjacent",
                                          f"{rid}__L{la}_vs_L{lb}_diff.png"),
                             title=f"{ttl} | {mode.upper()} | layer {la} vs {lb}",
                             subtitle=f"Jaccard={c['jaccard']:.2f}", label_a=f"L{la} only",
                             label_b=f"L{lb} only")
                save_binary_rp(c["R_crp"],
                               os.path.join(out_root, "04_creative_comparisons", "layer_adjacent",
                                            f"{rid}__L{la}_vs_L{lb}_crp.png"),
                               title=f"{ttl} | {mode.upper()} | layer CRP {la} vs {lb}",
                               subtitle=f"sync={c['crp_diag_sync_frac']:.2f}",
                               xlabel=f"L{lb} step j", ylabel=f"L{la} step i")
            # all layer pairs: difference RPs
            for ai in range(len(valid)):
                for bi in range(ai + 1, len(valid)):
                    a, b = valid[ai], valid[bi]
                    c = compare_rps(Dl[a], Dl[b], target_rr=RR, theiler=THEILER, X_a=hl[a], X_b=hl[b])
                    la = int(layers[a]) if a < len(layers) else a
                    lb = int(layers[b]) if b < len(layers) else b
                    save_diff_rp(c["R_a"], c["R_b"],
                                 os.path.join(out_root, "04_creative_comparisons", "layer_pairwise",
                                              tag, f"{rid}__L{la}_vs_L{lb}_diff.png"),
                                 title=f"{ttl} | {mode.upper()} | layer {la} vs {lb} diff-RP",
                                 subtitle=f"Jaccard={c['jaccard']:.2f}",
                                 label_a=f"L{la} only", label_b=f"L{lb} only")
                    if ai == 0 and bi == len(valid) - 1 and len(valid) > 2:
                        save_diff_rp(c["R_a"], c["R_b"],
                                     os.path.join(out_root, "04_creative_comparisons", "layer_adjacent",
                                                  f"{rid}__L{la}_vs_L{lb}_diff.png"),
                                     title=f"{ttl} | {mode.upper()} | layer {la} vs {lb} diff-RP",
                                     subtitle=f"Jaccard={c['jaccard']:.2f}",
                                     label_a=f"L{la} only", label_b=f"L{lb} only")
                        save_binary_rp(c["R_crp"],
                                       os.path.join(out_root, "04_creative_comparisons", "layer_adjacent",
                                                    f"{rid}__L{la}_vs_L{lb}_crp.png"),
                                       title=f"{ttl} | {mode.upper()} | layer CRP {la} vs {lb}",
                                       subtitle=f"sync={c['crp_diag_sync_frac']:.2f}",
                                       xlabel=f"L{lb} step j", ylabel=f"L{la} step i")
        return cat
    except Exception:
        traceback.print_exc()
        raise
    return cat


def render_mode_pair(task):
    """Cross-mode difference and cross-recurrence plot for h_ref_read."""
    try:
        out_root, a, b = task["out_root"], task["a"], task["b"]
        za = np.load(a["path"], allow_pickle=True)
        zb = np.load(b["path"], allow_pickle=True)
        ha = za["h_ref_read"].astype(np.float32)
        hb = zb["h_ref_read"].astype(np.float32)
        T = min(ha.shape[0], hb.shape[0])
        ha, hb = ha[:T], hb[:T]
        Da = pairwise_distance(ha, metric="cosine")
        Db = pairwise_distance(hb, metric="cosine")
        c = compare_rps(Da, Db, target_rr=RR, theiler=THEILER, X_a=ha, X_b=hb)
        tag = a["tag"]
        pi = int(a["meta"].get("prompt_index", 0))
        m1, m2 = a["mode"], b["mode"]
        suf = phase_suffix(a)
        base = os.path.join(out_root, "04_creative_comparisons", "mode_pairs")
        sub = f"Jaccard={c['jaccard']:.2f} DET={c['rqa_a']['det']:.2f}/{c['rqa_b']['det']:.2f}"
        save_diff_rp(c["R_a"], c["R_b"],
                     os.path.join(base, f"{tag}__p{pi}{suf}__{m1}_vs_{m2}__read_diff.png"),
                     title=f"{pretty(tag)} | {m1.upper()} vs {m2.upper()} | readout diff-RP",
                     subtitle=sub, label_a=f"{m1} only", label_b=f"{m2} only")
        save_binary_rp(c["R_crp"],
                       os.path.join(base, f"{tag}__p{pi}{suf}__{m1}_vs_{m2}__read_crp.png"),
                       title=f"{pretty(tag)} | {m1.upper()} vs {m2.upper()} | readout CRP",
                       subtitle=f"sync={c['crp_diag_sync_frac']:.2f} T={T}",
                       xlabel=f"{m2} step j", ylabel=f"{m1} step i")
        return [dict(run=f"{tag}__p{pi}{suf}__{m1}_vs_{m2}", phase=a["phase"], tag=tag,
                     mode=f"{m1}_vs_{m2}", prompt_idx=pi, R=a["R"], r=a.get("r", ""), kind="mode_pair",
                     layer="", pass_idx="", rr=RR, jaccard=c["jaccard"],
                     crp_sync=c["crp_diag_sync_frac"])]
    except Exception:
        traceback.print_exc()
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="results/looped")
    ap.add_argument("--out", default="results/looped/rp_suite")
    ap.add_argument("--phases", default="main,rsweep")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-runs", type=int, default=0)
    args = ap.parse_args()
    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    os.makedirs(args.out, exist_ok=True)
    runs = discover(args.runs_root, phases)
    if args.limit_runs:
        runs = runs[:args.limit_runs]
    print(f"discovered {len(runs)} runs with saved reference states")
    tasks = [dict(out_root=args.out, **r) for r in runs]
    catalog = []
    with Pool(processes=args.workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(render_run, tasks)):
            catalog.extend(rows)
            if (i + 1) % 10 == 0:
                print(f"  rendered {i+1}/{len(tasks)} runs, {len(catalog)} catalog rows", flush=True)
    # cross-mode pairs within same tag/prompt
    groups = {}
    for r in runs:
        pi = int(r["meta"].get("prompt_index", 0))
        rk = r.get("r")
        if r["phase"] in ("calib", "calib_lh"):
            rk = float(rk) if rk is not None else None
        else:
            rk = None
        gkey = (r["phase"], r["tag"], pi, r["R"], rk)
        groups.setdefault(gkey, {})[r["mode"]] = r
    mtasks = []
    for gkey, modes in groups.items():
        ms = [m for m in ("ar", "tf", "loop", "replay", "crn") if m in modes]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                mtasks.append(dict(out_root=args.out, a=modes[ms[i]], b=modes[ms[j]]))
    print(f"rendering {len(mtasks)} cross-mode pairs")
    if mtasks:
        with Pool(processes=args.workers) as pool:
            for rows in pool.imap_unordered(render_mode_pair, mtasks):
                catalog.extend(rows)
    # catalog
    catdir = os.path.join(args.out, "06_catalog")
    os.makedirs(catdir, exist_ok=True)
    keys = []
    for r in catalog:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(catdir, "rp_catalog.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in catalog:
            w.writerow(r)
    counts = {}
    # Curated selections
    cur = os.path.join(args.out, "05_remarkable_curated")
    if os.path.isdir(cur):
        shutil.rmtree(cur)
    os.makedirs(cur, exist_ok=True)
    picks = []
    for r in runs:
        tag, mode = r["tag"], r["mode"]
        pi = int(r["meta"].get("prompt_index", 0))
        rid = make_rid(tag, pi, mode, r["phase"], r["R"], r.get("r"))
        src = os.path.join(args.out, "04_creative_comparisons", "token_events",
                           f"{rid}__read_events.png")
        if os.path.exists(src):
            dst = os.path.join(cur, "token_events", f"{rid}__read_events.png")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            picks.append(dst)
        # layer contrast first vs last
        if r.get("has_layers") and len(r.get("layers", [])) >= 2:
            ls = r["layers"]
            src = os.path.join(args.out, "04_creative_comparisons", "layer_adjacent",
                               f"{rid}__L{ls[0]}_vs_L{ls[-1]}_diff.png")
            if os.path.exists(src):
                dst = os.path.join(cur, "layer_contrast", f"{rid}__first_vs_last_layer.png")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                picks.append(dst)
    # mode contrasts
    for gkey, modes in groups.items():
        phase, tag, pi, Rg, rg = gkey
        anyrun = next(iter(modes.values()))
        suf = phase_suffix(anyrun)
        for m1, m2 in (("loop", "replay"), ("ar", "tf"), ("loop", "crn")):
            if m1 in modes and m2 in modes:
                src = os.path.join(args.out, "04_creative_comparisons", "mode_pairs",
                                   f"{tag}__p{pi}{suf}__{m1}_vs_{m2}__read_diff.png")
                if os.path.exists(src):
                    dst = os.path.join(cur, "mode_contrast", f"{tag}__p{pi}{suf}__{m1}_vs_{m2}.png")
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
                    picks.append(dst)
    with open(os.path.join(cur, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Curated recurrence plots\n\n")
        f.write("Selected automatically from the full suite: token-event RPs, first-vs-last\n")
        f.write("layer diff-RPs, and closed-loop vs replay / AR vs TF / loop vs CRN\n")
        f.write("mode contrasts. Full catalog in `../06_catalog/rp_catalog.csv`.\n\n")
        f.write(f"Total curated copies: {len(picks)}\n")
    # Count after curation so the manifest includes every delivered PNG.
    counts = {}
    for root, _, files in os.walk(args.out):
        pngs = [f for f in files if f.endswith(".png")]
        if pngs:
            rel = os.path.relpath(root, args.out).replace("\\", "/")
            counts[rel] = len(pngs)
    with open(os.path.join(catdir, "counts.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)
    total = sum(counts.values())
    print(f"total PNGs (including curated): {total}")
    readme = f"""# Looped-LM recurrence-plot suite

Generated by `scripts/looped/generate_rp_suite.py` from saved reference trajectories.
This directory contains **{total:,} PNGs** and a machine-readable catalog.

## Layout

- `01_reference_read/<model>/`: binary and continuous RPs for the reference readout trajectory.
- `02_pass_axis/<model>/`: one RP per within-token loop-pass boundary; adjacent-pass and first-vs-last difference/CRP plots.
- `03_layer_axis/<model>/`: one RP per probed hidden layer.
- `04_creative_comparisons/`: cosine-vs-Euclidean, threshold sensitivity, token-event overlays, adjacent/all-pairs layer contrasts, and cross-mode readout comparisons.
- `05_remarkable_curated/`: automatically selected token-event, first-vs-last-layer, and LOOP/REPLAY, AR/TF, LOOP/CRN examples.
- `06_catalog/rp_catalog.csv`: one row per RP/RQA calculation, with model, phase, mode, R, layer/pass, and RQA metrics.
- `06_catalog/counts.json`: exact PNG count by folder.

`phase` distinguishes `main`, `main_rand` (random initialization, if saved states exist), `rsweep`, `calib`, and `calib_lh`. Filenames include suffixes when a model/mode occurs in more than one phase or at multiple calibration radii.

## Definitions

For a reference trajectory $h_t \\in \\mathbb{{R}}^D$ (readout, pass boundary, or hidden layer):

1. **Distance:** cosine distance $d_{{ij}} = 1 - \\cos(h_i,h_j)$, computed in float64 from the saved float16 states. The Euclidean comparison uses the same states without normalization.
2. **Threshold:** one global distance threshold per trajectory, chosen as the off-Theiler-line quantile giving target recurrence rate RR = 0.03. Thus $R_{{ij}}=1$ iff $d_{{ij}}\\leq\\epsilon$. The diagonal is retained for display and excluded from statistics.
3. **Theiler window:** Theiler = 1 excludes only $|i-j|<1$ (the diagonal); no temporal near-neighbor band is imposed.
4. **RR:** recurrence points divided by valid off-diagonal pairs; approximately 0.03 by construction.
5. **DET:** fraction of recurrence points lying on diagonal lines of length at least 2. Higher DET means more repeated local state sequences, not proof of chaos.
6. **LAM:** fraction of recurrence points lying on vertical lines of length at least 2. Higher LAM means a state remains similar for a longer run of later steps.
7. **ENTR:** Shannon entropy (natural logarithms) of the diagonal-line-length distribution.
8. **TT:** mean length of vertical lines of length at least 2.
9. **Difference RP:** blue marks recurrences present only in A, red only in B, black in both.
10. **Cross-recurrence plot (CRP):** $C_{{ij}}=R^A_{{ij}}\\land R^B_{{ij}}$ for two independently thresholded trajectories; diagonal synchronization is the mean of $C_{{ii}}$ over valid indices.
11. **Jaccard:** intersection divided by union of the two thresholded recurrence matrices over valid off-Theiler entries.

The token-event overlay marks the median first top-1 flip across perturbed rows. A detected token loop is an exact repeated terminal token sequence with period 1--128 and at least 24 tokens of tail (see `detect_loop_onset`).

## Archive and transfer

From the repository root:

```bash
python -m zipfile -c looped_rp_suite.zip results/looped/rp_suite
scp looped_rp_suite.zip spark:~/LLM/
```

On spark:

```bash
cd ~/LLM
unzip -q looped_rp_suite.zip -d rp_delivery
```
"""
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"curated {len(picks)} images -> {cur}")


if __name__ == "__main__":
    main()
