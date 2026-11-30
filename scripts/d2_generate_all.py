"""Unified high-throughput Correlation Dimension (D2) suite generator (~1,000+ PNGs).

Produces a structured folder tree:
  01_first_layer/<mode_or_controls>/<model>/
  02_last_layer/<mode_or_controls>/<model>/
  03_truncated_pre_loop/{first_layer,last_layer}/
  04_creative_comparisons/...
  05_remarkable_curated/<phenomenon>/
  06_data_for_pdf/d2_catalog.{csv,json} & d2_curves_cache.npz
"""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import csv
import glob
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chaos_llm.d2.engine import (
    analyze_distance_matrix,
    analyze_point_cloud,
    loop_screen,
    make_synthetic_attractor,
    pairwise_distance,
)
from chaos_llm.d2.plotting import save_comparison_overlay_png, save_d2_single_png
from chaos_llm.rp.metrics import detect_loop_onset

CONTROL_MODELS = {
    "mamba", "mamba130", "mamba370", "mamba790",
    "pythia", "pythia410", "pythia410_step0",
    "randqwen", "randqwen_g0.35", "randqwen_g1.0", "randqwen_g4.0",
}


def _is_ctrl(model: str) -> bool:
    return model in CONTROL_MODELS or any(model.startswith(p) for p in ("mamba", "pythia", "randqwen"))


def _safe_load_npz(path: str) -> Optional[Dict[str, np.ndarray]]:
    try:
        with np.load(path, allow_pickle=True) as d:
            return {k: d[k] for k in d.files}
    except Exception:
        return None


def _meta_from_npz(d: Dict[str, np.ndarray]) -> Dict[str, Any]:
    if "meta_json" in d:
        try:
            raw = d["meta_json"].item() if hasattr(d["meta_json"], "item") else str(d["meta_json"])
            return json.loads(raw)
        except Exception:
            pass
    return {}


def _pack_curve(res: Dict[str, Any]) -> np.ndarray:
    """Pack [4, n_eps] float32 array (eps_rel, C_w0, C_prim, slope_prim) for PDF re-export."""
    w = int(res["primary_theiler"])
    eps_r = np.asarray(res["eps_rel"], dtype=np.float32)
    c0 = np.asarray(res["curves"].get(0, res["curves"][w]), dtype=np.float32)
    cp = np.asarray(res["curves"][w], dtype=np.float32)
    # align slope_prim (length = count(cp > 0)) back onto n_eps grid
    sp_full = np.full_like(cp, np.nan, dtype=np.float32)
    ok = cp > 0
    sp = np.asarray(res["slope_prim"], dtype=np.float32)
    if np.count_nonzero(ok) == sp.size:
        sp_full[ok] = sp
    return np.vstack([eps_r, c0, cp, sp_full])


def _record_from_res(
    pid: str,
    png_path: str,
    suite_root: str,
    category: str,
    model: str,
    layer: str,
    mode: str,
    prompt: str,
    temperature: Any,
    pert_tag: str,
    metric: str,
    source_file: str,
    res: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    f = res["fit"]
    lp = res["loop"]
    rec: Dict[str, Any] = {
        "plot_id": pid,
        "png_relpath": os.path.relpath(png_path, suite_root).replace("\\", "/"),
        "category": category,
        "model": model,
        "is_control": _is_ctrl(model),
        "layer": layer,
        "mode": mode,
        "prompt": str(prompt),
        "temperature": str(temperature),
        "pert_tag": pert_tag,
        "metric": metric,
        "source_file": source_file,
        "N": int(res["n"]),
        "dim": int(res.get("dim", -1)),
        "d_typ": float(res["d_typ"]),
        "dist_cv": float(res["dist_cv"]),
        "primary_theiler": int(res["primary_theiler"]),
        "d2": float(f["d2"]),
        "intercept": float(f["intercept"]),
        "r2": float(f["r2"]),
        "rmse": float(f["rmse"]),
        "eps_lo": float(f["eps_lo"]),
        "eps_hi": float(f["eps_hi"]),
        "fit_decades": float(f["fit_decades"]),
        "band_decades": float(f["band_decades"]),
        "strict_decades": float(f["strict_decades"]),
        "er_bound": float(f["er_bound"]),
        "quality_flag": f["quality_flag"],
        "has_two_regimes": bool(f["has_two_regimes"]),
        "d2_low": float(f["d2_low"]),
        "d2_bulk": float(f["d2_bulk"]),
        "eps_break": float(f["eps_break"]),
        "twonn_mle": float(res["twonn"].get("mle", float("nan"))),
        "twonn_cdf": float(res["twonn"].get("cdf_fit", float("nan"))),
        "mle_k5": float(res["mle"].get("5", float("nan"))),
        "mle_k10": float(res["mle"].get("10", float("nan"))),
        "mle_k20": float(res["mle"].get("20", float("nan"))),
        "is_loop": bool(lp["is_loop"]),
        "loop_period": int(lp["period"]) if lp["period"] is not None else -1,
        "loop_prominence": float(lp["prominence"]),
        "loop_coverage": float(lp["coverage"]),
        "rel_nearest": float(lp["rel_nearest"]),
    }
    if extra:
        rec.update(extra)
    return rec


def _emit_single_d2(
    X: Optional[np.ndarray],
    out_dir: str,
    stem: str,
    title: str,
    model: str,
    layer: str,
    mode: str,
    prompt: str,
    source_file: str,
    suite_root: str,
    curve_bag: Dict[str, np.ndarray],
    token_ids: Optional[np.ndarray] = None,
    D_pre: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    temperature: Any = "greedy",
    pert_tag: str = "ref",
    also_truncated: bool = True,
    also_cosine_cmp: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[np.ndarray]]:
    if D_pre is None:
        assert X is not None
        if X.shape[0] < 60:
            return [], None, None
        D = pairwise_distance(X, metric=metric, compute_dtype=np.float64, out_dtype=np.float32)
        dim_val = int(X.shape[1])
    else:
        D = np.asarray(D_pre, dtype=np.float32)
        if D.shape[0] < 60:
            return [], None, None
        dim_val = -1

    res = analyze_distance_matrix(D, theilers=(0, 50), n_eps=100, primary_theiler=50, compute_nn=True)
    res["metric"] = metric
    res["dim"] = dim_val

    png_path = os.path.join(out_dir, f"{stem}.png")
    save_d2_single_png(res, png_path, title=title)
    pid = f"{layer}__{mode}__{model}__{stem}"
    curve_bag[pid] = _pack_curve(res)
    recs = [_record_from_res(pid, png_path, suite_root, "single_d2", model, layer, mode, prompt, temperature, pert_tag, metric, source_file, res)]

    # Pre-loop truncation if trajectory collapses into a loop
    if also_truncated:
        D_cos = D if metric == "cosine" else (pairwise_distance(X, metric="cosine") if X is not None else None)
        linfo = detect_loop_onset(D=D_cos, token_ids=token_ids)
        onset = linfo["onset_idx"] if linfo["has_loop"] else None
        if onset is None and res["loop"]["is_loop"]:
            # Fallback state-level onset when token_ids didn't match exactly (drifting loop)
            lag = res["loop"].get("period")
            if lag is not None and lag >= 1:
                dg = np.diagonal(D, int(lag)) / max(res["d_typ"], 1e-30)
                hits = np.flatnonzero(dg < 0.15)
                if hits.size >= 20:
                    onset = int(hits[0])
        if onset is not None and onset >= 100 and (D.shape[0] - onset) >= 60:
            trunc_sub = "first_layer" if "first" in layer else "last_layer"
            t_dir = os.path.join(suite_root, "03_truncated_pre_loop", trunc_sub)
            D_cut = D[:onset, :onset]
            res_cut = analyze_distance_matrix(D_cut, theilers=(0, 50), n_eps=100, primary_theiler=50, compute_nn=True)
            res_cut["metric"] = metric
            res_cut["dim"] = dim_val
            cut_p = os.path.join(t_dir, f"{model}__{mode}__{stem}__pre_loop.png")
            save_d2_single_png(res_cut, cut_p, title=f"{title} [Pre-Loop 0:{onset}]")
            tpid = f"trunc__{pid}"
            curve_bag[tpid] = _pack_curve(res_cut)
            recs.append(_record_from_res(tpid, cut_p, suite_root, "truncated_pre_loop", model, layer, mode, prompt, temperature, pert_tag, metric, source_file, res_cut, extra={"full_d2": res["fit"]["d2"], "full_N": int(D.shape[0]), "loop_onset": int(onset)}))

            if also_cosine_cmp:
                cmp_p = os.path.join(t_dir, f"{model}__{mode}__{stem}__full_vs_preloop.png")
                save_comparison_overlay_png(
                    [("Full (with loop)", res, "#dc2626", "-"), (f"Pre-loop (0:{onset})", res_cut, "#2563eb", "--")],
                    cmp_p,
                    title=f"{model} | Full vs Pre-Loop D2 ({mode}, {prompt}, {layer})",
                    subtitle=f"Onset@{onset} | Full D2={res['fit']['d2']:.2f} -> Pre-loop D2={res_cut['fit']['d2']:.2f}",
                )
                recs.append(_record_from_res(f"trunc_cmp__{pid}", cmp_p, suite_root, "truncated_pre_loop_cmp", model, layer, mode, prompt, temperature, pert_tag, metric, source_file, res_cut, extra={"full_d2": res["fit"]["d2"], "loop_onset": int(onset)}))

    if also_cosine_cmp and X is not None and metric == "euclidean":
        res_cos = analyze_point_cloud(X, metric="cosine", theilers=(0, 50), n_eps=100, primary_theiler=50)
        cdir = os.path.join(suite_root, "04_creative_comparisons", "euclidean_vs_cosine")
        cp = os.path.join(cdir, f"euc_vs_cos__{model}__{mode}__{stem}__{layer}.png")
        save_comparison_overlay_png(
            [("Euclidean", res, "#1d4ed8", "-"), ("Cosine", res_cos, "#059669", "--")],
            cp,
            title=f"{model} | Euclidean vs Cosine D2 ({mode}, {prompt}, {layer})",
            subtitle=f"Euc D2={res['fit']['d2']:.2f} (2NN={res['twonn']['mle']:.2f}) | Cos D2={res_cos['fit']['d2']:.2f} (2NN={res_cos['twonn']['mle']:.2f})",
        )
        recs.append(_record_from_res(f"euc_cos__{pid}", cp, suite_root, "euclidean_vs_cosine", model, layer, mode, prompt, temperature, pert_tag, "euc_vs_cos", source_file, res, extra={"cos_d2": res_cos["fit"]["d2"], "cos_twonn": res_cos["twonn"]["mle"]}))

    return recs, res, D


def _process_unit(task: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    kind = task["kind"]
    suite_root = task["suite_root"]
    recs: List[Dict[str, Any]] = []
    bags: Dict[str, np.ndarray] = {}

    if kind == "synthetic":
        skind = task["syn_kind"]
        X = make_synthetic_attractor(skind, n=task.get("n", 2500), seed=task.get("seed", 0))
        sub, _, _ = _emit_single_d2(
            X, out_dir=os.path.join(suite_root, "04_creative_comparisons", "synthetic_controls"),
            stem=f"syn_{skind}", title=f"Synthetic Control | {skind}",
            model=f"syn_{skind}", layer="state", mode="synthetic", prompt=skind,
            source_file="synthetic", suite_root=suite_root, curve_bag=bags,
            also_truncated=False,
        )
        for r in sub:
            r["category"] = "synthetic_control"
            r["is_control"] = True
        return sub, bags

    if kind == "spark_npy":
        D = np.load(task["path"]).astype(np.float32)
        sub, _, _ = _emit_single_d2(
            None,
            out_dir=os.path.join(suite_root, "02_last_layer", "spark_big_models", task["model"]),
            stem=task["stem"],
            title=f"{task['model']} | AR Free-Run | {task['prompt']} | Last Layer",
            model=task["model"], layer="last", mode="ar_greedy", prompt=task["prompt"],
            source_file=task["rel"], suite_root=suite_root, curve_bag=bags,
            D_pre=D, metric="euclidean", also_truncated=True,
        )
        return sub, bags

    if kind == "dim_acts":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        acts = d["acts"]
        gids = d["gen_ids"]
        L_last = acts.shape[1] - 1
        for pi in range(acts.shape[0]):
            s0, _, _ = _emit_single_d2(
                acts[pi, 0], out_dir=os.path.join(suite_root, "01_first_layer", "dim_acts_layer0", task["model"]),
                stem=f"prompt_{pi}", title=f"{task['model']} | AR | dim_p{pi} | Layer 0 (TokEmb)",
                model=task["model"], layer="layer0", mode="ar_greedy", prompt=f"dim_p{pi}",
                source_file=task["rel"], suite_root=suite_root, curve_bag=bags,
                token_ids=gids[pi], also_truncated=False,
            )
            s1, r1, _ = _emit_single_d2(
                acts[pi, 1], out_dir=os.path.join(suite_root, "01_first_layer", "dim_acts", task["model"]),
                stem=f"prompt_{pi}", title=f"{task['model']} | AR | dim_p{pi} | Layer 1",
                model=task["model"], layer="first", mode="ar_greedy", prompt=f"dim_p{pi}",
                source_file=task["rel"], suite_root=suite_root, curve_bag=bags,
                token_ids=gids[pi], also_truncated=True,
            )
            sL, rL, _ = _emit_single_d2(
                acts[pi, L_last], out_dir=os.path.join(suite_root, "02_last_layer", "dim_acts", task["model"]),
                stem=f"prompt_{pi}", title=f"{task['model']} | AR | dim_p{pi} | Layer {L_last}",
                model=task["model"], layer="last", mode="ar_greedy", prompt=f"dim_p{pi}",
                source_file=task["rel"], suite_root=suite_root, curve_bag=bags,
                token_ids=gids[pi], also_truncated=True, also_cosine_cmp=(pi == 0),
            )
            recs.extend(s0); recs.extend(s1); recs.extend(sL)
            if r1 is not None and rL is not None:
                p_fl = os.path.join(suite_root, "04_creative_comparisons", "first_vs_last_layer", f"fl_{task['model']}__dim_p{pi}.png")
                save_comparison_overlay_png(
                    [("Layer 1", r1, "#2563eb", "--"), (f"Layer {L_last} (Last)", rL, "#dc2626", "-")],
                    p_fl,
                    title=f"{task['model']} | Layer 1 vs Last Layer D2 (dim_p{pi})",
                    subtitle=f"L1 D2={r1['fit']['d2']:.2f} (2NN={r1['twonn']['mle']:.2f}) -> Last D2={rL['fit']['d2']:.2f} (2NN={rL['twonn']['mle']:.2f})",
                )
                recs.append(_record_from_res(f"cmp_fl_{task['model']}_p{pi}", p_fl, suite_root, "first_vs_last_layer", task["model"], "first_vs_last", "ar_greedy", f"dim_p{pi}", "greedy", "ref", "euclidean", task["rel"], rL, extra={"l1_d2": r1["fit"]["d2"], "l1_twonn": r1["twonn"]["mle"]}))
        return recs, bags

    if kind == "local_single_hlast":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        X = d.get("h_last", d.get("h_ref"))
        if X is None:
            return [], {}
        sub, _, _ = _emit_single_d2(
            X[:3000], out_dir=os.path.join(suite_root, "02_last_layer", task["subdir"]),
            stem=task["stem"], title=task["title"],
            model=task["model"], layer="last", mode=task["mode"], prompt=task["prompt"],
            temperature=task.get("T", "greedy"), source_file=task["rel"], suite_root=suite_root, curve_bag=bags,
            token_ids=d.get("gen_ids", d.get("greedy_ids")),
            also_truncated=True, also_cosine_cmp=task.get("cos_cmp", False),
        )
        return sub, bags

    if kind == "extracted_single":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        meta = _meta_from_npz(d)
        mkey = meta.get("model", task["model"])
        mode = meta.get("mode", task["mode"])
        prompt = str(meta.get("prompt", task["prompt"]))
        Tval = meta.get("T", task.get("T", "greedy"))
        ctrl = _is_ctrl(mkey)
        tok_ids = d.get("gen_ids", d.get("greedy_ids", d.get("fed_ids")))
        sub_b = os.path.join("controls", mkey) if ctrl else os.path.join(task["bucket"], mkey)
        max_n = task.get("max_n", 2500)

        X1 = d["h_first"][:max_n]
        XL = d["h_last"][:max_n]
        t_cut = tok_ids[:max_n] if tok_ids is not None else None

        s1, r1, _ = _emit_single_d2(
            X1, out_dir=os.path.join(suite_root, "01_first_layer", sub_b),
            stem=task["stem"], title=f"{mkey} | {mode} (T={Tval}) | {prompt} | Layer 1",
            model=mkey, layer="first", mode=mode, prompt=prompt, temperature=Tval,
            source_file=task["rel"], suite_root=suite_root, curve_bag=bags, token_ids=t_cut,
            also_truncated=True, also_cosine_cmp=False,
        )
        sL, rL, _ = _emit_single_d2(
            XL, out_dir=os.path.join(suite_root, "02_last_layer", sub_b),
            stem=task["stem"], title=f"{mkey} | {mode} (T={Tval}) | {prompt} | Layer Last",
            model=mkey, layer="last", mode=mode, prompt=prompt, temperature=Tval,
            source_file=task["rel"], suite_root=suite_root, curve_bag=bags, token_ids=t_cut,
            also_truncated=True, also_cosine_cmp=task.get("creative", False),
        )
        recs.extend(s1); recs.extend(sL)

        if task.get("creative", False) and r1 is not None and rL is not None:
            p_fl = os.path.join(suite_root, "04_creative_comparisons", "first_vs_last_layer", f"fl_{mkey}__{task['stem']}.png")
            save_comparison_overlay_png(
                [("Layer 1", r1, "#2563eb", "--"), ("Last Layer", rL, "#dc2626", "-")],
                p_fl,
                title=f"{mkey} | Layer 1 vs Last Layer ({mode}, T={Tval}, {prompt})",
                subtitle=f"L1 D2={r1['fit']['d2']:.2f} -> Last D2={rL['fit']['d2']:.2f}",
            )
            recs.append(_record_from_res(f"cmp_fl_{mkey}_{task['stem']}", p_fl, suite_root, "first_vs_last_layer", mkey, "first_vs_last", mode, prompt, Tval, "ref", "euclidean", task["rel"], rL, extra={"l1_d2": r1["fit"]["d2"]}))

        if "h_layer0" in d:
            s0, _, _ = _emit_single_d2(
                d["h_layer0"][:max_n], out_dir=os.path.join(suite_root, "01_first_layer", "legacy_pecs_layer0"),
                stem=task["stem"], title=f"ds15 | AR Layer 0 (TokEmb) | {prompt}",
                model="ds15", layer="layer0", mode="ar_pecs", prompt=prompt, source_file=task["rel"],
                suite_root=suite_root, curve_bag=bags, token_ids=t_cut, also_truncated=False,
            )
            recs.extend(s0)
        return recs, bags

    if kind == "extracted_paired":
        # Covers tf_existing, tf_extra, paired_ar, paired_sampling
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        meta = _meta_from_npz(d)
        mkey = meta.get("model", task["model"])
        mode = meta.get("mode", task["mode"])
        prompt = str(meta.get("prompt", task["prompt"]))
        Tval = meta.get("T", task.get("T", "greedy"))
        radii = d.get("radii", np.array([0.0, 0.01, 0.3]))
        ctrl = _is_ctrl(mkey)
        base_sub = os.path.join("controls", mkey) if ctrl else os.path.join(task["bucket"], mkey)
        fids = d.get("fed_ids", d.get("gen_ids"))

        for lname, arr_k, suite_top in [("first", "h_first", "01_first_layer"), ("last", "h_last", "02_last_layer")]:
            arr = d[arr_k]
            res_map: Dict[int, Dict[str, Any]] = {}
            ri_list = [0, arr.shape[0] - 1] if arr.shape[0] > 1 else [0]
            for ri in ri_list:
                ptag = "ref" if ri == 0 else f"pert_r{float(radii[ri]):.3g}"
                toks = fids[ri] if (fids is not None and fids.ndim == 2 and ri < fids.shape[0]) else fids
                sub, r_out, _ = _emit_single_d2(
                    arr[ri], out_dir=os.path.join(suite_root, suite_top, base_sub),
                    stem=f"{mode}__{prompt}__{ptag}", title=f"{mkey} | {mode} ({ptag}) | {prompt} | Layer {lname}",
                    model=mkey, layer=lname, mode=mode, prompt=prompt, temperature=Tval, pert_tag=ptag,
                    source_file=task["rel"], suite_root=suite_root, curve_bag=bags, token_ids=toks,
                    also_truncated=(ri == 0),
                )
                recs.extend(sub)
                if r_out is not None:
                    res_map[ri] = r_out

            hi = arr.shape[0] - 1
            if 0 in res_map and hi > 0 and hi in res_map:
                p_pu = os.path.join(suite_root, "04_creative_comparisons", "perturbed_vs_unperturbed", f"{mode}__{mkey}__{prompt}__{lname}.png")
                save_comparison_overlay_png(
                    [("Unperturbed (r=0)", res_map[0], "#1d4ed8", "-"), (f"Perturbed (r={float(radii[hi]):.3g})", res_map[hi], "#dc2626", "--")],
                    p_pu,
                    title=f"{mkey} | {mode} Perturbed vs Ref ({prompt}, {lname})",
                    subtitle=f"Ref D2={res_map[0]['fit']['d2']:.2f} vs Pert D2={res_map[hi]['fit']['d2']:.2f}",
                )
                recs.append(_record_from_res(f"pu_{mode}_{mkey}_{prompt}_{lname}", p_pu, suite_root, "perturbed_vs_unperturbed", mkey, lname, mode, prompt, Tval, "pert_vs_ref", "euclidean", task["rel"], res_map[hi], extra={"ref_d2": res_map[0]["fit"]["d2"]}))

                # Creative: Tangent residual difference trajectory dh_t = h'_t - h_t
                if lname == "last" and task.get("do_tangent", False):
                    dh = arr[hi].astype(np.float64) - arr[0].astype(np.float64)
                    if float(np.std(dh)) > 1e-8:
                        s_t, _, _ = _emit_single_d2(
                            dh, out_dir=os.path.join(suite_root, "04_creative_comparisons", "tangent_residual_d2"),
                            stem=f"tangent__{mode}__{mkey}__{prompt}",
                            title=f"{mkey} | Tangent Diff dh_t=h'_t-h_t ({mode}, r={float(radii[hi]):.3g}, {prompt})",
                            model=mkey, layer="last", mode=f"{mode}_tangent", prompt=prompt, temperature=Tval,
                            pert_tag="dh", source_file=task["rel"], suite_root=suite_root, curve_bag=bags,
                            also_truncated=False,
                        )
                        for r in s_t:
                            r["category"] = "tangent_residual_d2"
                        recs.extend(s_t)
        return recs, bags

    if kind == "paired_loop_replay":
        dl = _safe_load_npz(task["loop_path"])
        dr = _safe_load_npz(task["replay_path"])
        if dl is None or dr is None:
            return [], {}
        meta_l = _meta_from_npz(dl)
        mkey = meta_l.get("model", task["model"])
        prompt = meta_l.get("prompt", task["prompt"])
        Tval = meta_l.get("T", task["T"])
        radii = dl.get("radii", np.array([0.0, 0.05, 0.3]))
        ctrl = _is_ctrl(mkey)
        loop_sub = os.path.join("controls", mkey) if ctrl else os.path.join("soft_loop", mkey)
        rep_sub = os.path.join("controls", mkey) if ctrl else os.path.join("replay", mkey)

        for lname, arr_k, suite_top in [("first", "h_first", "01_first_layer"), ("last", "h_last", "02_last_layer")]:
            XL = dl[arr_k]
            XR = dr[arr_k]
            res_l_map: Dict[int, Dict[str, Any]] = {}
            res_r_map: Dict[int, Dict[str, Any]] = {}
            keep_mid = abs(float(Tval) - 1.0) < 1e-6 and prompt == "history_of_computing"

            for ri in range(XL.shape[0]):
                if ri not in (0, XL.shape[0] - 1) and not keep_mid:
                    continue
                ptag = "ref" if ri == 0 else f"pert_r{float(radii[ri]):.3g}"
                sl, rl, _ = _emit_single_d2(
                    XL[ri], out_dir=os.path.join(suite_root, suite_top, loop_sub),
                    stem=f"loop__{prompt}__T{Tval}__{ptag}",
                    title=f"{mkey} | Closed Soft-Loop T={Tval} ({ptag}) | {prompt} | {lname}",
                    model=mkey, layer=lname, mode="soft_loop", prompt=prompt, temperature=Tval, pert_tag=ptag,
                    source_file=task["rel_loop"], suite_root=suite_root, curve_bag=bags,
                    token_ids=dl.get("fed_ids")[ri] if "fed_ids" in dl else None, also_truncated=(ri == 0),
                )
                recs.extend(sl)
                if rl is not None:
                    res_l_map[ri] = rl
                if ri > 0:
                    sr, rr, _ = _emit_single_d2(
                        XR[ri], out_dir=os.path.join(suite_root, suite_top, rep_sub),
                        stem=f"replay__{prompt}__T{Tval}__{ptag}",
                        title=f"{mkey} | Replay T={Tval} ({ptag}) | {prompt} | {lname}",
                        model=mkey, layer=lname, mode="replay", prompt=prompt, temperature=Tval, pert_tag=ptag,
                        source_file=task["rel_replay"], suite_root=suite_root, curve_bag=bags,
                        token_ids=dr.get("fed_ids")[ri] if "fed_ids" in dr else None, also_truncated=False,
                    )
                    recs.extend(sr)
                    if rr is not None:
                        res_r_map[ri] = rr

            # Creative comparison: Closed Loop vs Replay overlay on same reference orbit!
            for ri in sorted(res_r_map.keys()):
                if ri not in res_l_map:
                    continue
                ptag = f"r{float(radii[ri]):.3g}"
                p_lr = os.path.join(suite_root, "04_creative_comparisons", "loop_vs_replay", f"{lname}_layer", f"lr__{mkey}__{prompt}__T{Tval}__{ptag}.png")
                entries = [
                    (f"Closed Loop ({ptag})", res_l_map[ri], "#dc2626", "-"),
                    (f"Replay ({ptag})", res_r_map[ri], "#2563eb", "--"),
                ]
                if 0 in res_l_map:
                    entries.append(("Unperturbed Ref (r=0)", res_l_map[0], "#111827", ":"))
                save_comparison_overlay_png(
                    entries,
                    p_lr,
                    title=f"{mkey} | Closed Soft-Loop vs Replay (T={Tval}, {ptag}, {prompt}, {lname})",
                    subtitle=f"Loop D2={res_l_map[ri]['fit']['d2']:.2f} (2NN={res_l_map[ri]['twonn']['mle']:.2f}) vs Replay D2={res_r_map[ri]['fit']['d2']:.2f} (2NN={res_r_map[ri]['twonn']['mle']:.2f})",
                )
                recs.append(_record_from_res(f"lr_{mkey}_{prompt}_T{Tval}_{ptag}_{lname}", p_lr, suite_root, "loop_vs_replay", mkey, lname, "loop_vs_replay", prompt, Tval, ptag, "euclidean", task["rel_loop"], res_l_map[ri], extra={"replay_d2": res_r_map[ri]["fit"]["d2"], "replay_twonn": res_r_map[ri]["twonn"]["mle"], "delta_d2": float(res_l_map[ri]["fit"]["d2"] - res_r_map[ri]["fit"]["d2"])}))

            # Also perturbed vs ref for loop
            hi = XL.shape[0] - 1
            if 0 in res_l_map and hi > 0 and hi in res_l_map:
                p_pu = os.path.join(suite_root, "04_creative_comparisons", "perturbed_vs_unperturbed", f"softloop__{mkey}__{prompt}__T{Tval}__{lname}.png")
                save_comparison_overlay_png(
                    [("Loop Ref (r=0)", res_l_map[0], "#1d4ed8", "-"), (f"Loop Pert (r={float(radii[hi]):.3g})", res_l_map[hi], "#dc2626", "--")],
                    p_pu,
                    title=f"{mkey} | SoftLoop Pert vs Ref (T={Tval}, {prompt}, {lname})",
                    subtitle=f"Ref D2={res_l_map[0]['fit']['d2']:.2f} vs Pert D2={res_l_map[hi]['fit']['d2']:.2f}",
                )
                recs.append(_record_from_res(f"sl_pu_{mkey}_{prompt}_T{Tval}_{lname}", p_pu, suite_root, "perturbed_vs_unperturbed", mkey, lname, "soft_loop", prompt, Tval, "pert_vs_ref", "euclidean", task["rel_loop"], res_l_map[hi], extra={"ref_d2": res_l_map[0]["fit"]["d2"]}))

            # Tangent difference dh_t for closed loop vs replay at r=0.3
            if lname == "last" and hi > 0 and task.get("do_tangent", False):
                for mtag, arr_src in [("loop_tangent", XL), ("replay_tangent", XR)]:
                    dh = arr_src[hi].astype(np.float64) - arr_src[0].astype(np.float64)
                    if float(np.std(dh)) > 1e-8:
                        st, _, _ = _emit_single_d2(
                            dh, out_dir=os.path.join(suite_root, "04_creative_comparisons", "tangent_residual_d2"),
                            stem=f"{mtag}__{mkey}__{prompt}__T{Tval}",
                            title=f"{mkey} | {mtag} dh_t (T={Tval}, r={float(radii[hi]):.3g}, {prompt})",
                            model=mkey, layer="last", mode=mtag, prompt=prompt, temperature=Tval,
                            pert_tag="dh", source_file=task["rel_loop"], suite_root=suite_root, curve_bag=bags,
                            also_truncated=False,
                        )
                        for r in st:
                            r["category"] = "tangent_residual_d2"
                        recs.extend(st)
        return recs, bags

    if kind == "crn_vs_ind_pair":
        dc = _safe_load_npz(task["crn_path"])
        di = _safe_load_npz(task["ind_path"])
        if dc is None or di is None:
            return [], {}
        mkey = task["model"]
        prompt = task["prompt"]
        for lname, arr_k in [("first", "h_first"), ("last", "h_last")]:
            rc = analyze_point_cloud(dc[arr_k][-1], metric="euclidean")
            ri_ = analyze_point_cloud(di[arr_k][-1], metric="euclidean")
            p_ci = os.path.join(suite_root, "04_creative_comparisons", "crn_vs_ind", f"crn_vs_ind__{mkey}__{prompt}__{lname}.png")
            save_comparison_overlay_png(
                [("CRN (shared noise)", rc, "#2563eb", "-"), ("Independent sampling", ri_, "#dc2626", "--")],
                p_ci,
                title=f"{mkey} | CRN vs Independent Sampling D2 ({prompt}, {lname})",
                subtitle=f"CRN D2={rc['fit']['d2']:.2f} vs Ind D2={ri_['fit']['d2']:.2f}",
            )
            recs.append(_record_from_res(f"crn_ind_{mkey}_{prompt}_{lname}", p_ci, suite_root, "crn_vs_ind", mkey, lname, "crn_vs_ind", prompt, "1.0", "pert_last", "euclidean", task["rel_crn"], rc, extra={"ind_d2": ri_["fit"]["d2"]}))
        return recs, bags

    return recs, bags


def _build_matched_mode_overlays(ext_root: str, suite_root: str) -> List[Dict[str, Any]]:
    """Create 4-to-5 mode overlays (AR vs TF vs SoftLoop vs Replay vs CRN) on matched model+prompt."""
    recs: List[Dict[str, Any]] = []
    out_dir = os.path.join(suite_root, "04_creative_comparisons", "generation_modes_matched")
    os.makedirs(out_dir, exist_ok=True)
    models = ["ds15", "qwen25", "qwen34", "qwen35", "phi", "mamba130", "pythia410", "randqwen_g1.0"]
    prompts = ["history_of_computing", "interstellar", "cybersecurity"]

    for mkey in models:
        for pname in prompts:
            for lname, arr_k in [("first", "h_first"), ("last", "h_last")]:
                entries = []
                # AR
                p_ar = os.path.join(ext_root, "paired_ar", mkey, f"{pname}.npz")
                if os.path.exists(p_ar):
                    d = _safe_load_npz(p_ar)
                    if d is not None:
                        entries.append(("AR Free-Run", analyze_point_cloud(d[arr_k][0]), "#111827", "-"))
                # TF
                p_tf = os.path.join(ext_root, "tf_extra", mkey, f"{pname}.npz")
                if os.path.exists(p_tf):
                    d = _safe_load_npz(p_tf)
                    if d is not None:
                        entries.append(("Teacher-Forced", analyze_point_cloud(d[arr_k][0]), "#059669", "-."))
                # SoftLoop & Replay at T=1.0
                p_lp = os.path.join(ext_root, "paired_loop_replay", mkey, f"{pname}__T1.0__loop.npz")
                p_rp = os.path.join(ext_root, "paired_loop_replay", mkey, f"{pname}__T1.0__replay.npz")
                if os.path.exists(p_lp):
                    d = _safe_load_npz(p_lp)
                    if d is not None:
                        entries.append(("Closed Soft-Loop (T=1)", analyze_point_cloud(d[arr_k][-1]), "#dc2626", "-"))
                if os.path.exists(p_rp):
                    d = _safe_load_npz(p_rp)
                    if d is not None:
                        entries.append(("Replay (T=1)", analyze_point_cloud(d[arr_k][-1]), "#2563eb", "--"))
                # CRN
                p_crn = os.path.join(ext_root, "paired_sampling", mkey, f"{pname}__crn.npz")
                if os.path.exists(p_crn):
                    d = _safe_load_npz(p_crn)
                    if d is not None:
                        entries.append(("CRN Sampling (T=1)", analyze_point_cloud(d[arr_k][-1]), "#d97706", ":"))

                if len(entries) >= 3:
                    op = os.path.join(out_dir, f"modes__{mkey}__{pname}__{lname}.png")
                    save_comparison_overlay_png(
                        entries,
                        op,
                        title=f"{mkey} | Generation Mode Comparison ({pname}, Layer {lname})",
                        subtitle="Matched prompt across AR, Teacher-Forced, Closed Soft-Loop, Replay, CRN",
                    )
                    recs.append(_record_from_res(f"modes_{mkey}_{pname}_{lname}", op, suite_root, "generation_modes_matched", mkey, lname, "multi_mode", pname, "1.0", "matched", "euclidean", "matched", entries[0][1]))
    return recs


def _discover_tasks(only_local: bool, only_extracted: bool, suite_root: str, ext_root: str) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    res_dir = os.path.join(REPO_ROOT, "results")

    if not only_extracted:
        for skind in ["henon", "lorenz", "torus3", "limit_cycle_drift", "gaussian_10d", "gaussian_50d", "random_walk_50d"]:
            tasks.append({"kind": "synthetic", "syn_kind": skind, "n": 2500})

        for model_dir, mlabel in [("ds14", "DeepSeek-14B"), ("phi4", "Phi-4-14B"), ("qwen314", "Qwen3-14B"), ("qwen35", "Qwen3.5-9B")]:
            d2_dir = os.path.join(REPO_ROOT, "results_big", model_dir, "d2")
            for idx, nf in enumerate(sorted(glob.glob(os.path.join(d2_dir, "dist_*_h_last.npy")))):
                bn = os.path.basename(nf).replace("dist_", "").replace("_h_last.npy", "")
                tasks.append({"kind": "spark_npy", "path": nf, "rel": os.path.relpath(nf, REPO_ROOT), "model": mlabel, "prompt": bn, "stem": f"{model_dir}__{bn}", "idx": idx})

        for mdir in sorted(glob.glob(os.path.join(res_dir, "local_data", "dim", "*"))):
            af = os.path.join(mdir, "acts.npz")
            if os.path.exists(af):
                tasks.append({"kind": "dim_acts", "path": af, "rel": os.path.relpath(af, REPO_ROOT), "model": os.path.basename(mdir)})

        for mdir in ["ds15", "qwen25_3b", "randqwen"]:
            for sf in sorted(glob.glob(os.path.join(res_dir, "softloop_states", mdir, "T*", "softloop.npz"))):
                Tlbl = os.path.basename(os.path.dirname(sf))
                subdir = os.path.join("controls", mdir) if _is_ctrl(mdir) else os.path.join("soft_loop_3000", mdir)
                tasks.append({"kind": "local_single_hlast", "path": sf, "rel": os.path.relpath(sf, REPO_ROOT), "subdir": subdir, "stem": f"{mdir}__{Tlbl}__s3000", "title": f"{mdir} | Soft-Loop {Tlbl} (3000 steps) | Layer Last", "model": mdir, "mode": "soft_loop", "prompt": "interstellar", "T": Tlbl, "cos_cmp": (Tlbl == "T1.0")})

        for llf in sorted(glob.glob(os.path.join(res_dir, "local_data", "long_last", "*.npz"))):
            bn = os.path.splitext(os.path.basename(llf))[0]
            tasks.append({"kind": "local_single_hlast", "path": llf, "rel": os.path.relpath(llf, REPO_ROOT), "subdir": os.path.join("ar_long_last", "ds15"), "stem": f"ds15__{bn}", "title": f"ds15 | AR Free-Run | {bn} | Layer Last", "model": "ds15", "mode": "ar_greedy", "prompt": bn, "cos_cmp": (bn in ("interstellar_travel", "cybersecurity"))})

    if not only_local and os.path.exists(ext_root):
        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "ar_existing", "*", "*", "*.npz")))):
            parts = os.path.relpath(f, os.path.join(ext_root, "ar_existing")).split(os.sep)
            mkey, subcat, stem = parts[0], parts[1], os.path.splitext(parts[2])[0]
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "ar_free_run", "mode": "ar_greedy", "prompt": stem, "stem": f"{subcat}__{stem}", "creative": (idx % 6 == 0)})

        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "pecs_ds15", "*.npz")))):
            stem = os.path.splitext(os.path.basename(f))[0]
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": "ds15", "bucket": "ar_pecs", "mode": "ar_pecs", "prompt": stem, "stem": f"pecs__{stem}", "creative": (idx < 3)})

        for f in sorted(glob.glob(os.path.join(ext_root, "long_single", "*.npz"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            mkey = stem.split("__")[0]
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "long_5000", "mode": "long_single", "prompt": stem, "stem": stem, "max_n": 5000, "creative": True})

        for f in sorted(glob.glob(os.path.join(ext_root, "tf_existing", "*.npz"))):
            mkey = os.path.basename(f).replace("_longtf.npz", "")
            tasks.append({"kind": "extracted_paired", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "teacher_forced", "mode": "teacher_forced", "prompt": "longtf", "do_tangent": True})

        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "tf_extra", "*", "*.npz")))):
            mkey = os.path.basename(os.path.dirname(f))
            prompt = os.path.splitext(os.path.basename(f))[0]
            tasks.append({"kind": "extracted_paired", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "teacher_forced", "mode": "teacher_forced", "prompt": prompt, "do_tangent": (idx % 4 == 0)})

        # Softloop existing (skip redundant k2/k3/k4 intermediate dirs & dense10 duplicates)
        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "softloop_existing", "*", "*.npz")))):
            mkey = os.path.basename(os.path.dirname(f))
            bn = os.path.splitext(os.path.basename(f))[0]
            if ("__k3__" in bn or "__k4__" in bn or "__k2__" in bn) and not _is_ctrl(mkey):
                continue
            if "pprompts" in bn and ("T0.1" in bn or "T0.3" in bn):
                continue
            if "softloop_dense10" in bn and ("__replay" in bn or not any(t in bn for t in ("T0.05", "T0.2", "T0.5", "T1.0", "T2.0"))):
                continue
            bucket = "sampling_crn_ind" if ("crn_" in bn or "ind_" in bn) else ("replay" if "replay" in bn else "soft_loop")
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": bucket, "mode": bucket, "prompt": bn, "stem": bn, "creative": ("long3000" in bn or ("T1.0" in bn and "longloop__" in bn))})

        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "paired_ar", "*", "*.npz")))):
            mkey = os.path.basename(os.path.dirname(f))
            prompt = os.path.splitext(os.path.basename(f))[0]
            tasks.append({"kind": "extracted_paired", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "ar_free_run", "mode": "free_run_ar", "prompt": prompt, "do_tangent": (idx % 4 == 0)})

        samp_pairs: Dict[Tuple[str, str], Dict[str, str]] = {}
        for f in sorted(glob.glob(os.path.join(ext_root, "paired_sampling", "*", "*.npz"))):
            mkey = os.path.basename(os.path.dirname(f))
            bn = os.path.splitext(os.path.basename(f))[0]
            prompt, smode = bn.rsplit("__", 1)
            tasks.append({"kind": "extracted_paired", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "sampling_crn_ind", "mode": smode, "prompt": prompt})
            samp_pairs.setdefault((mkey, prompt), {})[smode] = f

        for (mkey, prompt), dpair in sorted(samp_pairs.items()):
            if "crn" in dpair and "ind" in dpair:
                tasks.append({"kind": "crn_vs_ind_pair", "model": mkey, "prompt": prompt, "crn_path": dpair["crn"], "ind_path": dpair["ind"], "rel_crn": os.path.relpath(dpair["crn"], ext_root)})

        for idx, lf in enumerate(sorted(glob.glob(os.path.join(ext_root, "paired_loop_replay", "*", "*__loop.npz")))):
            rf = lf.replace("__loop.npz", "__replay.npz")
            if not os.path.exists(rf):
                continue
            mkey = os.path.basename(os.path.dirname(lf))
            bn = os.path.splitext(os.path.basename(lf))[0].replace("__loop", "")
            prompt, tpart = bn.rsplit("__T", 1)
            tasks.append({"kind": "paired_loop_replay", "loop_path": lf, "replay_path": rf, "rel_loop": os.path.relpath(lf, ext_root), "rel_replay": os.path.relpath(rf, ext_root), "model": mkey, "prompt": prompt, "T": tpart, "do_tangent": (abs(float(tpart) - 1.0) < 1e-6 and prompt == "history_of_computing")})

    for t in tasks:
        t["suite_root"] = suite_root
    return tasks


def curate_remarkable(records: List[Dict[str, Any]], suite_root: str, target_max: int = 80) -> List[Dict[str, Any]]:
    cur_dir = os.path.join(suite_root, "05_remarkable_curated")
    if os.path.exists(cur_dir):
        shutil.rmtree(cur_dir)
    os.makedirs(cur_dir, exist_ok=True)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "01_loops_and_preloop": [],
        "02_two_regime_powerlaws": [],
        "03_loop_vs_replay": [],
        "04_generation_modes": [],
        "05_controls_mamba_pythia_randqwen": [],
        "06_spark_big_models": [],
        "07_layers_metrics_and_tangents": [],
        "08_synthetic_and_valid_plateaus": [],
    }
    for r in records:
        cat = r["category"]
        if cat in ("truncated_pre_loop", "truncated_pre_loop_cmp"):
            buckets["01_loops_and_preloop"].append(r)
        elif cat == "loop_vs_replay":
            buckets["03_loop_vs_replay"].append(r)
        elif cat in ("generation_modes_matched", "crn_vs_ind"):
            buckets["04_generation_modes"].append(r)
        elif cat in ("first_vs_last_layer", "euclidean_vs_cosine", "tangent_residual_d2"):
            buckets["07_layers_metrics_and_tangents"].append(r)
        elif cat == "synthetic_control":
            buckets["08_synthetic_and_valid_plateaus"].append(r)
        elif r["model"] in ("DeepSeek-14B", "Phi-4-14B", "Qwen3-14B", "Qwen3.5-9B"):
            buckets["06_spark_big_models"].append(r)
        elif r["is_control"]:
            buckets["05_controls_mamba_pythia_randqwen"].append(r)
        elif r.get("has_two_regimes"):
            buckets["02_two_regime_powerlaws"].append(r)
        elif r.get("quality_flag") == "valid_plateau":
            buckets["08_synthetic_and_valid_plateaus"].append(r)
        else:
            buckets["04_generation_modes"].append(r)

    chosen: List[Dict[str, Any]] = []
    per_bucket = max(6, target_max // len(buckets))
    for bname, items in buckets.items():
        if not items:
            continue
        seen_sig = set()
        # Sort to favor clean R2, non-nan D2, diverse models/layers
        items_sorted = sorted(items, key=lambda x: (x.get("layer", ""), x.get("model", ""), -(float(x.get("fit_decades", 0.0) or 0.0))))
        picked = 0
        for strict in (True, False):
            for it in items_sorted:
                if picked >= per_bucket:
                    break
                sig = (it["model"], it["layer"], it["mode"]) if strict else (it["model"], it["layer"], it["mode"], it["prompt"], it["temperature"], it.get("pert_tag", ""))
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                src_p = os.path.join(suite_root, it["png_relpath"])
                if not os.path.exists(src_p):
                    continue
                dst_dir = os.path.join(cur_dir, bname)
                os.makedirs(dst_dir, exist_ok=True)
                dst_name = it["png_relpath"].replace("/", "__")
                shutil.copy2(src_p, os.path.join(dst_dir, dst_name))
                chosen.append({**it, "curated_bucket": bname, "curated_file": os.path.join(bname, dst_name).replace("\\", "/")})
                picked += 1
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-local", action="store_true")
    ap.add_argument("--only-extracted", action="store_true")
    ap.add_argument("--out-root", default=os.path.join(REPO_ROOT, "results", "d2_suite"))
    ap.add_argument("--extracted-root", default=os.path.join(REPO_ROOT, "results", "rp_extracted"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.clean:
        for sub in ("01_first_layer", "02_last_layer", "03_truncated_pre_loop", "04_creative_comparisons", "05_remarkable_curated", "06_data_for_pdf"):
            p = os.path.join(args.out_root, sub)
            if os.path.exists(p):
                shutil.rmtree(p)

    tasks = _discover_tasks(args.only_local, args.only_extracted, args.out_root, args.extracted_root)
    print(f"[d2_generate_all] Discovered {len(tasks)} tasks -> {args.out_root} (workers={args.workers})", flush=True)

    all_records: List[Dict[str, Any]] = []
    curve_store: Dict[str, np.ndarray] = {}

    if args.workers <= 1:
        for i, t in enumerate(tasks):
            sub_recs, bag = _process_unit(t)
            all_records.extend(sub_recs)
            curve_store.update(bag)
            if (i + 1) % 25 == 0 or (i + 1) == len(tasks):
                print(f"  progress {i+1}/{len(tasks)} -> {len(all_records)} plots ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (sub_recs, bag) in enumerate(ex.map(_process_unit, tasks)):
                all_records.extend(sub_recs)
                curve_store.update(bag)
                if (i + 1) % 25 == 0 or (i + 1) == len(tasks):
                    print(f"  progress {i+1}/{len(tasks)} -> {len(all_records)} plots ({time.perf_counter()-t0:.1f}s)", flush=True)

    if not args.only_local and os.path.exists(args.extracted_root):
        all_records.extend(_build_matched_mode_overlays(args.extracted_root, args.out_root))

    curated = curate_remarkable(all_records, args.out_root, target_max=72)

    data_dir = os.path.join(args.out_root, "06_data_for_pdf")
    os.makedirs(data_dir, exist_ok=True)
    if all_records:
        all_keys = sorted({k for r in all_records for k in r.keys()})
        with open(os.path.join(data_dir, "d2_catalog.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            for r in all_records:
                w.writerow({k: r.get(k, "") for k in all_keys})
    with open(os.path.join(data_dir, "d2_catalog.json"), "w", encoding="utf-8") as f:
        json.dump({"n_plots": len(all_records), "n_curated": len(curated), "records": all_records, "curated": curated}, f, indent=2)
    if curve_store:
        np.savez_compressed(os.path.join(data_dir, "d2_curves_cache.npz"), **curve_store)

    print(f"[d2_generate_all] DONE in {time.perf_counter()-t0:.1f}s: {len(all_records)} plots, {len(curated)} curated.", flush=True)


if __name__ == "__main__":
    main()
