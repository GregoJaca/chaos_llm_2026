"""Unified high-throughput RP & creative comparison suite generator (~1,000 single-PNG RPs).

Sets single-threaded BLAS per worker before importing numpy to avoid OpenBLAS
oversubscription under ProcessPoolExecutor on Windows/Linux.
Outputs cleanly organized under ``--out-root`` (default ``results/rp_suite/``):
  01_first_layer/<mode_or_controls>/
  02_last_layer/<mode_or_controls>/
  03_truncated_pre_loop/{first_layer,last_layer}/
  04_creative_comparisons/...
  05_remarkable_curated/<phenomenon>/
  06_data_for_pdf/rp_catalog.csv & rp_catalog.json & rp_packed_cache.npz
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

from chaos_llm.rp.metrics import (
    compare_rps,
    compute_rqa,
    detect_loop_onset,
    pairwise_distance,
    threshold_matrix,
)
from chaos_llm.rp.plotting import _downsample_binary_or, save_binary_rp, save_continuous_rp, save_diff_rp

SUITE_ROOT = os.path.join(REPO_ROOT, "results", "rp_suite")
EXTRACTED_ROOT = os.path.join(REPO_ROOT, "results", "rp_extracted")
CONTROL_MODELS = {
    "mamba", "mamba130", "mamba370", "mamba790",
    "pythia", "pythia410", "pythia410_step0",
    "randqwen", "randqwen_g0.35", "randqwen_g1.0", "randqwen_g4.0",
}

TARGET_RR = 0.05


def _pack_bool(R: np.ndarray, max_dim: int = 1200) -> Tuple[np.ndarray, Tuple[int, int]]:
    R_ds = _downsample_binary_or(np.asarray(R, dtype=bool), max_dim=max_dim)
    return np.packbits(R_ds.ravel()), R_ds.shape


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


def _fmt_sub(rqa: Dict[str, float], eps: float, extra: str = "") -> str:
    s = f"N={int(rqa['n_rows'])} RR={rqa['rr']:.3f} eps={eps:.3f} DET={rqa['det']:.2f} LAM={rqa['lam']:.2f} TT={rqa['tt']:.1f}"
    return f"{s} | {extra}" if extra else s


def _emit_single_layer_rp(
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
    pack_bag: Dict[str, Any],
    token_ids: Optional[np.ndarray] = None,
    D_pre: Optional[np.ndarray] = None,
    metric: str = "cosine",
    temperature: Any = "greedy",
    pert_tag: str = "ref",
    also_truncated: bool = True,
    also_fan: bool = False,
    also_continuous: bool = False,
    rr: float = TARGET_RR,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Optional[np.ndarray]]:
    if D_pre is None:
        assert X is not None
        if X.shape[0] < 30:
            return [], None, None
        D = pairwise_distance(X, metric=metric, compute_dtype=np.float32)
    else:
        D = np.asarray(D_pre, dtype=np.float32)
        if D.shape[0] < 30:
            return [], None, None

    R, info = threshold_matrix(D, target_rr=rr, method="quantile", theiler=1)
    rqa = compute_rqa(R, theiler=1, symmetric=True)
    loop_info = detect_loop_onset(D=D, token_ids=token_ids)
    onset = loop_info["onset_idx"] if loop_info["has_loop"] else None

    png_path = os.path.join(out_dir, f"{stem}.png")
    extra_tag = f"loop@{onset}(p={loop_info['period']})" if onset is not None else "no-loop"
    save_binary_rp(
        R,
        png_path,
        title=title,
        subtitle=_fmt_sub(rqa, info["eps"], extra=extra_tag),
        xlabel="Step j" if ("soft" in mode or "replay" in mode or "crn" in mode or "ind" in mode) else "Token index j",
        ylabel="Step i" if ("soft" in mode or "replay" in mode or "crn" in mode or "ind" in mode) else "Token index i",
        onset_idx=onset,
    )

    pid = f"{layer}__{mode}__{model}__{stem}"
    packed, pshape = _pack_bool(R)
    pack_bag[pid] = (packed, pshape, "binary")

    records: List[Dict[str, Any]] = [{
        "plot_id": pid,
        "png_relpath": os.path.relpath(png_path, suite_root).replace("\\", "/"),
        "category": "single_rp",
        "model": model,
        "is_control": _is_ctrl(model),
        "layer": layer,
        "mode": mode,
        "prompt": prompt,
        "temperature": str(temperature),
        "pert_tag": pert_tag,
        "metric": metric,
        "threshold_method": f"quantile_rr{rr:.2f}",
        "target_rr": rr,
        "eps": float(info["eps"]),
        "N": int(D.shape[0]),
        "has_loop": bool(loop_info["has_loop"]),
        "loop_onset": onset if onset is not None else -1,
        "loop_period": loop_info["period"] if loop_info["period"] is not None else -1,
        "source_file": source_file,
        "pack_shape": f"{pshape[0]}x{pshape[1]}",
        **rqa,
    }]

    if also_truncated and onset is not None and onset >= 80 and (D.shape[0] - onset) >= 40:
        trunc_sub = "first_layer" if "first" in layer else "last_layer"
        t_dir = os.path.join(suite_root, "03_truncated_pre_loop", trunc_sub)
        full_p = os.path.join(t_dir, f"{model}__{mode}__{stem}__01_full_marked.png")
        cut_p = os.path.join(t_dir, f"{model}__{mode}__{stem}__02_pre_loop_cut.png")
        save_binary_rp(R, full_p, title=f"{title} [Full @{onset}]", subtitle=_fmt_sub(rqa, info["eps"], extra=extra_tag), onset_idx=onset)

        D_cut = D[:onset, :onset]
        R_cut, info_cut = threshold_matrix(D_cut, target_rr=rr, method="quantile", theiler=1)
        rqa_cut = compute_rqa(R_cut, theiler=1, symmetric=True)
        save_binary_rp(R_cut, cut_p, title=f"{title} [Pre-Loop 0:{onset}]", subtitle=_fmt_sub(rqa_cut, info_cut["eps"], extra="pre-collapse"))
        tpid = f"trunc__{pid}"
        tp, ts = _pack_bool(R_cut)
        pack_bag[tpid] = (tp, ts, "binary")
        records.append({
            **records[0],
            "plot_id": tpid,
            "png_relpath": os.path.relpath(cut_p, suite_root).replace("\\", "/"),
            "category": "truncated_pre_loop",
            "N": int(onset),
            "eps": float(info_cut["eps"]),
            "pack_shape": f"{ts[0]}x{ts[1]}",
            **rqa_cut,
        })

    if also_fan:
        f_dir = os.path.join(suite_root, "04_creative_comparisons", "fan_adaptive", f"{layer}_layer")
        R_fan, info_fan = threshold_matrix(D, target_rr=rr, method="fan", theiler=1)
        rqa_fan = compute_rqa(R_fan, theiler=1, symmetric=False)
        f_path = os.path.join(f_dir, f"{model}__{mode}__{stem}__fan.png")
        save_binary_rp(R_fan, f_path, title=f"{title} [FAN Local Adaptive]", subtitle=_fmt_sub(rqa_fan, info_fan["eps"], extra="local-density corrected"))
        fpid = f"fan__{pid}"
        fp, fs = _pack_bool(R_fan)
        pack_bag[fpid] = (fp, fs, "binary")
        records.append({**records[0], "plot_id": fpid, "png_relpath": os.path.relpath(f_path, suite_root).replace("\\", "/"), "category": "fan_adaptive", "threshold_method": f"fan_rr{rr:.2f}", "eps": float(info_fan["eps"]), "pack_shape": f"{fs[0]}x{fs[1]}", **rqa_fan})

    if also_continuous:
        c_dir = os.path.join(suite_root, "04_creative_comparisons", "continuous_maps", f"{layer}_layer")
        c_path = os.path.join(c_dir, f"{model}__{mode}__{stem}__dist.png")
        save_continuous_rp(D, c_path, title=f"{title} [Distance Map]", subtitle=f"N={D.shape[0]} median={np.median(D):.3f} DET@0.05={rqa['det']:.2f}", cmap="viridis_r", cbar_label="Euclidean dist" if metric == "euclidean" else "Cosine dist")
        records.append({**records[0], "plot_id": f"cont__{pid}", "png_relpath": os.path.relpath(c_path, suite_root).replace("\\", "/"), "category": "continuous_map", "threshold_method": "unthresholded"})

    return records, D, R


def _process_unit(task: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    kind = task["kind"]
    suite_root = task["suite_root"]
    recs: List[Dict[str, Any]] = []
    packs: Dict[str, Any] = {}

    if kind == "spark_npy":
        D = np.load(task["path"]).astype(np.float32)
        sub, _, _ = _emit_single_layer_rp(
            None,
            out_dir=os.path.join(suite_root, "02_last_layer", "spark_big_models", task["model"]),
            stem=task["stem"],
            title=f"{task['model']} | AR Free-Run | {task['prompt']} | Last Layer",
            model=task["model"], layer="last", mode="ar_greedy", prompt=task["prompt"],
            source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
            D_pre=D, metric="euclidean", also_truncated=True,
            also_fan=(task["idx"] < 3), also_continuous=(task["idx"] < 3),
        )
        return sub, packs

    if kind == "dim_acts":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        acts = d["acts"]
        gids = d["gen_ids"]
        L_last = acts.shape[1] - 1
        for pi in range(acts.shape[0]):
            sub1, D1, _ = _emit_single_layer_rp(
                acts[pi, 1], out_dir=os.path.join(suite_root, "01_first_layer", "dim_acts", task["model"]),
                stem=f"prompt_{pi}", title=f"{task['model']} | AR | dim_p{pi} | Layer 1",
                model=task["model"], layer="first", mode="ar_greedy", prompt=f"dim_p{pi}",
                source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
                token_ids=gids[pi], also_truncated=True, also_fan=(pi == 0), also_continuous=(pi == 0),
            )
            subL, DL, _ = _emit_single_layer_rp(
                acts[pi, L_last], out_dir=os.path.join(suite_root, "02_last_layer", "dim_acts", task["model"]),
                stem=f"prompt_{pi}", title=f"{task['model']} | AR | dim_p{pi} | Layer {L_last}",
                model=task["model"], layer="last", mode="ar_greedy", prompt=f"dim_p{pi}",
                source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
                token_ids=gids[pi], also_truncated=True, also_fan=(pi == 0), also_continuous=(pi == 0),
            )
            recs.extend(sub1); recs.extend(subL)
            if D1 is not None and DL is not None:
                cmp = compare_rps(DL, D1, target_rr=TARGET_RR, theiler=1, X_a=acts[pi, L_last], X_b=acts[pi, 1])
                fl_dir = os.path.join(suite_root, "04_creative_comparisons", "first_vs_last")
                dp = os.path.join(fl_dir, f"diff_{task['model']}__dim_p{pi}.png")
                cp = os.path.join(fl_dir, f"crp_{task['model']}__dim_p{pi}.png")
                save_diff_rp(cmp["R_a"], cmp["R_b"], dp, title=f"{task['model']} | Last vs Layer 1 Diff-RP (dim_p{pi})", subtitle=f"Jaccard={cmp['jaccard']:.2f} DET_L={cmp['rqa_a']['det']:.2f} DET_1={cmp['rqa_b']['det']:.2f}", label_a="Last Layer only", label_b="Layer 1 only")
                save_binary_rp(cmp["R_crp"], cp, title=f"{task['model']} | Cross-Layer CRP (Last vs Layer 1, dim_p{pi})", subtitle=f"CRP_DET={cmp['rqa_crp']['det']:.2f} sync={cmp['crp_diag_sync_frac']:.2f}", xlabel="Layer 1 Step j", ylabel="Last Layer Step i")
                recs.append({"plot_id": f"cmp_fl_{task['model']}_p{pi}", "png_relpath": os.path.relpath(dp, suite_root).replace("\\", "/"), "category": "first_vs_last_diff", "model": task["model"], "is_control": _is_ctrl(task["model"]), "layer": "first_vs_last", "mode": "ar_greedy", "prompt": f"dim_p{pi}", "temperature": "greedy", "pert_tag": "ref", "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp["info_a"]["eps"], "N": int(acts.shape[2]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel"], "jaccard": float(cmp["jaccard"]), "dist_corr": float(cmp["dist_corr"]), "crp_sync": float(cmp.get("crp_diag_sync_frac", 0.0)), **cmp["rqa_a"]})
        return recs, packs

    if kind == "local_single_hlast":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        X = d.get("h_last", d.get("h_ref"))
        if X is None:
            return [], {}
        sub, _, _ = _emit_single_layer_rp(
            X[:3000], out_dir=os.path.join(suite_root, "02_last_layer", task["subdir"]),
            stem=task["stem"], title=task["title"],
            model=task["model"], layer="last", mode=task["mode"], prompt=task["prompt"],
            temperature=task.get("T", "greedy"), source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
            token_ids=d.get("gen_ids", d.get("greedy_ids")),
            also_truncated=True, also_fan=task.get("fan", False), also_continuous=task.get("cont", False),
        )
        return sub, packs

    if kind == "local_single_hfirst":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        X = d.get("h1", d.get("e_ref"))
        if X is None:
            return [], {}
        sub, _, _ = _emit_single_layer_rp(
            X[:1500], out_dir=os.path.join(suite_root, "01_first_layer", task["subdir"]),
            stem=task["stem"], title=task["title"],
            model=task["model"], layer=task.get("layer_label", "first"), mode=task["mode"], prompt=task["prompt"],
            temperature=task.get("T", "greedy"), source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
            token_ids=d.get("gen_ids", d.get("greedy_ids")), also_truncated=True,
        )
        return sub, packs

    if kind == "tf_tangent_residual":
        d = _safe_load_npz(task["path"])
        if d is None or "dh_last" not in d:
            return [], {}
        sub, _, _ = _emit_single_layer_rp(
            d["dh_last"][0, 0], out_dir=os.path.join(suite_root, "04_creative_comparisons", "tf_tangent_residual"),
            stem=f"{task['model']}__tf_dh_last", title=f"{task['model']} | TF Perturbation Tangent Evolution (dh_last)",
            model=task["model"], layer="last", mode="tf_tangent", prompt="p0",
            source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
            token_ids=d.get("gen_ids"), also_truncated=False,
        )
        return sub, packs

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
        tok_ids = d.get("gen_ids", d.get("greedy_ids"))
        sub_b = os.path.join("controls", mkey) if ctrl else os.path.join(task["bucket"], mkey)

        X1 = d["h_first"][:2000]
        XL = d["h_last"][:2000]
        t_cut = tok_ids[:2000] if tok_ids is not None else None
        s1, D1, _ = _emit_single_layer_rp(
            X1, out_dir=os.path.join(suite_root, "01_first_layer", sub_b),
            stem=task["stem"], title=f"{mkey} | {mode} (T={Tval}) | {prompt} | Layer 1",
            model=mkey, layer="first", mode=mode, prompt=prompt, temperature=Tval,
            source_file=task["rel"], suite_root=suite_root, pack_bag=packs, token_ids=t_cut,
            also_truncated=True, also_fan=task.get("creative", False), also_continuous=task.get("creative", False),
        )
        sL, DL, _ = _emit_single_layer_rp(
            XL, out_dir=os.path.join(suite_root, "02_last_layer", sub_b),
            stem=task["stem"], title=f"{mkey} | {mode} (T={Tval}) | {prompt} | Layer Last",
            model=mkey, layer="last", mode=mode, prompt=prompt, temperature=Tval,
            source_file=task["rel"], suite_root=suite_root, pack_bag=packs, token_ids=t_cut,
            also_truncated=True, also_fan=task.get("creative", False), also_continuous=task.get("creative", False),
        )
        recs.extend(s1); recs.extend(sL)

        if task.get("creative", False) and D1 is not None and DL is not None:
            cmp = compare_rps(DL, D1, target_rr=TARGET_RR, theiler=1, X_a=XL, X_b=X1)
            fl_dir = os.path.join(suite_root, "04_creative_comparisons", "first_vs_last")
            dp = os.path.join(fl_dir, f"diff_{mkey}__{task['stem']}.png")
            cp = os.path.join(fl_dir, f"crp_{mkey}__{task['stem']}.png")
            save_diff_rp(cmp["R_a"], cmp["R_b"], dp, title=f"{mkey} | Last vs Layer 1 Diff ({mode}, T={Tval}, {prompt})", subtitle=f"Jaccard={cmp['jaccard']:.2f} DET_L={cmp['rqa_a']['det']:.2f} DET_1={cmp['rqa_b']['det']:.2f}", label_a="Last Layer only", label_b="Layer 1 only")
            save_binary_rp(cmp["R_crp"], cp, title=f"{mkey} | Cross-Layer CRP ({mode}, T={Tval}, {prompt})", subtitle=f"CRP_DET={cmp['rqa_crp']['det']:.2f} dist_corr={cmp['dist_corr']:.2f}", xlabel="Layer 1 Step j", ylabel="Last Layer Step i")
            recs.append({"plot_id": f"cmp_fl_{mkey}_{task['stem']}", "png_relpath": os.path.relpath(dp, suite_root).replace("\\", "/"), "category": "first_vs_last_diff", "model": mkey, "is_control": ctrl, "layer": "first_vs_last", "mode": mode, "prompt": prompt, "temperature": str(Tval), "pert_tag": "ref", "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp["info_a"]["eps"], "N": int(XL.shape[0]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel"], "jaccard": float(cmp["jaccard"]), "dist_corr": float(cmp["dist_corr"]), "crp_sync": float(cmp.get("crp_diag_sync_frac", 0.0)), **cmp["rqa_a"]})
        if "h_layer0" in d and task.get("creative", False):
            s0, _, _ = _emit_single_layer_rp(
                d["h_layer0"][:2000], out_dir=os.path.join(suite_root, "01_first_layer", "legacy_pecs_layer0"),
                stem=task["stem"], title=f"ds15 | AR Legacy Layer 0 (TokEmb) | {prompt}",
                model="ds15", layer="layer0", mode="ar_pecs", prompt=prompt, source_file=task["rel"],
                suite_root=suite_root, pack_bag=packs, token_ids=t_cut, also_truncated=False,
            )
            recs.extend(s0)
        return recs, packs

    if kind == "extracted_tf":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        meta = _meta_from_npz(d)
        mkey = meta.get("model", task["model"])
        radii = d.get("radii", np.array([0.0, 0.01, 0.3]))
        ctrl = _is_ctrl(mkey)
        bucket = os.path.join("controls", mkey) if ctrl else os.path.join("teacher_forced", mkey)
        gids = d.get("gen_ids")
        for lname, arr_k, suite_top in [("first", "h_first", "01_first_layer"), ("last", "h_last", "02_last_layer")]:
            arr = d[arr_k]
            Ds = {}
            for ri in range(arr.shape[0]):
                ptag = "ref" if ri == 0 else f"pert_r{float(radii[ri]):.3g}"
                sub, D, _ = _emit_single_layer_rp(
                    arr[ri], out_dir=os.path.join(suite_root, suite_top, bucket),
                    stem=f"tf_{mkey}__{ptag}", title=f"{mkey} | Teacher-Forced ({ptag}) | Layer {lname}",
                    model=mkey, layer=lname, mode="teacher_forced", prompt="longtf",
                    pert_tag=ptag, source_file=task["rel"], suite_root=suite_root, pack_bag=packs,
                    token_ids=gids, also_truncated=True,
                )
                recs.extend(sub)
                Ds[ri] = D
            hi = arr.shape[0] - 1
            if 0 in Ds and hi in Ds and Ds[0] is not None and Ds[hi] is not None:
                cmp = compare_rps(Ds[hi], Ds[0], target_rr=TARGET_RR, theiler=1, X_a=arr[hi], X_b=arr[0])
                pdir = os.path.join(suite_root, "04_creative_comparisons", "perturbed_vs_unperturbed", f"{lname}_layer")
                p_diff = os.path.join(pdir, f"tf_diff_{mkey}.png")
                p_crp = os.path.join(pdir, f"tf_crp_{mkey}.png")
                save_diff_rp(cmp["R_a"], cmp["R_b"], p_diff, title=f"{mkey} | TF Perturbed (r={float(radii[hi]):.2g}) vs Ref | Layer {lname}", subtitle=f"Jaccard={cmp['jaccard']:.2f} dist_corr={cmp['dist_corr']:.2f}", label_a="TF Perturbed only", label_b="TF Ref only")
                save_binary_rp(cmp["R_crp"], p_crp, title=f"{mkey} | TF Cross-RP (Pert vs Ref) | Layer {lname}", subtitle=f"sync={cmp['crp_diag_sync_frac']:.2f} div@{cmp['crp_diag_first_div']}")
                recs.append({"plot_id": f"tf_pu_{mkey}_{lname}", "png_relpath": os.path.relpath(p_diff, suite_root).replace("\\", "/"), "category": "perturbed_vs_unperturbed", "model": mkey, "is_control": ctrl, "layer": lname, "mode": "teacher_forced", "prompt": "longtf", "temperature": "greedy", "pert_tag": "pert_vs_ref", "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp["info_a"]["eps"], "N": int(arr.shape[1]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel"], "jaccard": float(cmp["jaccard"]), "dist_corr": float(cmp["dist_corr"]), "crp_sync": float(cmp.get("crp_diag_sync_frac", 0.0)), **cmp["rqa_a"]})
        return recs, packs

    if kind == "extracted_paired_ar_or_samp":
        d = _safe_load_npz(task["path"])
        if d is None:
            return [], {}
        meta = _meta_from_npz(d)
        mkey = meta.get("model", task["model"])
        mode = meta.get("mode", task["mode"])
        prompt = meta.get("prompt", task["prompt"])
        radii = d.get("radii", np.array([0.0, 0.05, 0.25]))
        ctrl = _is_ctrl(mkey)
        base_sub = os.path.join("controls", mkey) if ctrl else os.path.join(task["bucket"], mkey)
        fids = d.get("fed_ids")
        for lname, arr_k, suite_top in [("first", "h_first", "01_first_layer"), ("last", "h_last", "02_last_layer")]:
            arr = d[arr_k]
            Ds = {}
            for ri in ([0, arr.shape[0] - 1] if arr.shape[0] > 1 else [0]):
                ptag = "ref" if ri == 0 else f"pert_r{float(radii[ri]):.3g}"
                toks = fids[ri] if (fids is not None and ri < fids.shape[0]) else None
                sub, D, _ = _emit_single_layer_rp(
                    arr[ri], out_dir=os.path.join(suite_root, suite_top, base_sub),
                    stem=f"{mode}__{prompt}__{ptag}", title=f"{mkey} | {mode} ({ptag}) | {prompt} | Layer {lname}",
                    model=mkey, layer=lname, mode=mode, prompt=prompt, pert_tag=ptag,
                    source_file=task["rel"], suite_root=suite_root, pack_bag=packs, token_ids=toks, also_truncated=True,
                )
                recs.extend(sub)
                Ds[ri] = D
            hi = arr.shape[0] - 1
            if 0 in Ds and hi > 0 and Ds[0] is not None and Ds[hi] is not None:
                cmp = compare_rps(Ds[hi], Ds[0], target_rr=TARGET_RR, theiler=1, X_a=arr[hi], X_b=arr[0])
                pdir = os.path.join(suite_root, "04_creative_comparisons", "perturbed_vs_unperturbed", f"{lname}_layer")
                p_diff = os.path.join(pdir, f"{mode}_diff_{mkey}__{prompt}.png")
                save_diff_rp(cmp["R_a"], cmp["R_b"], p_diff, title=f"{mkey} | {mode} Pert (r={float(radii[hi]):.2g}) vs Ref ({prompt}, {lname})", subtitle=f"Jaccard={cmp['jaccard']:.2f} dist_corr={cmp['dist_corr']:.2f}", label_a="Perturbed only", label_b="Unperturbed only")
                save_binary_rp(cmp["R_crp"], os.path.join(pdir, f"{mode}_crp_{mkey}__{prompt}.png"), title=f"{mkey} | {mode} CRP (Pert vs Ref, {prompt}, {lname})", subtitle=f"sync={cmp['crp_diag_sync_frac']:.2f} div@{cmp['crp_diag_first_div']}")
                save_continuous_rp(cmp["D_diff"], os.path.join(pdir, f"{mode}_distdiff_{mkey}__{prompt}.png"), title=f"{mkey} | {mode} Signed Dist Diff (Pert - Ref, {prompt}, {lname})", subtitle=f"mean|dD|={cmp['mean_abs_dist_diff']:.3f}", cmap="RdBu_r", cbar_label="D_pert - D_ref", symmetric_zero=True)
                recs.append({"plot_id": f"{mode}_pu_{mkey}_{prompt}_{lname}", "png_relpath": os.path.relpath(p_diff, suite_root).replace("\\", "/"), "category": "perturbed_vs_unperturbed", "model": mkey, "is_control": ctrl, "layer": lname, "mode": mode, "prompt": prompt, "temperature": "1.0", "pert_tag": "pert_vs_ref", "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp["info_a"]["eps"], "N": int(arr.shape[1]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel"], "jaccard": float(cmp["jaccard"]), "dist_corr": float(cmp["dist_corr"]), "crp_sync": float(cmp.get("crp_diag_sync_frac", 0.0)), **cmp["rqa_a"]})
        return recs, packs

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

        for lname, arr_k, suite_top in [("first", "h_first", "01_first_layer"), ("last", "h_last", "02_last_layer")]:
            XL = dl[arr_k]
            XR = dr[arr_k]
            loop_sub = os.path.join("controls", mkey) if ctrl else os.path.join("soft_loop", mkey)
            rep_sub = os.path.join("controls", mkey) if ctrl else os.path.join("replay", mkey)

            keep_intermediate = abs(float(Tval) - 1.0) < 1e-6 and prompt == "history_of_computing"
            D_l0, D_r_map, D_l_map = None, {}, {}
            for ri in range(XL.shape[0]):
                if ri not in (0, XL.shape[0] - 1) and not keep_intermediate:
                    continue
                ptag = "ref" if ri == 0 else f"pert_r{float(radii[ri]):.3g}"
                s_l, D_l, _ = _emit_single_layer_rp(
                    XL[ri], out_dir=os.path.join(suite_root, suite_top, loop_sub),
                    stem=f"loop__{prompt}__T{Tval}__{ptag}", title=f"{mkey} | Closed Soft-Loop T={Tval} ({ptag}) | {prompt} | {lname}",
                    model=mkey, layer=lname, mode="soft_loop", prompt=prompt, temperature=Tval, pert_tag=ptag,
                    source_file=task["rel_loop"], suite_root=suite_root, pack_bag=packs,
                    also_truncated=True, also_fan=(ri == 0 and Tval in (0.5, 1.0)), also_continuous=(ri == 0 and Tval == 1.0),
                )
                recs.extend(s_l)
                D_l_map[ri] = D_l
                if ri == 0:
                    D_l0 = D_l
                else:
                    s_r, D_r, _ = _emit_single_layer_rp(
                        XR[ri], out_dir=os.path.join(suite_root, suite_top, rep_sub),
                        stem=f"replay__{prompt}__T{Tval}__{ptag}", title=f"{mkey} | Replay T={Tval} ({ptag}) | {prompt} | {lname}",
                        model=mkey, layer=lname, mode="replay", prompt=prompt, temperature=Tval, pert_tag=ptag,
                        source_file=task["rel_replay"], suite_root=suite_root, pack_bag=packs, also_truncated=True,
                    )
                    recs.extend(s_r)
                    D_r_map[ri] = D_r

            cmp_ris = ([1, XL.shape[0] - 1] if (XL.shape[0] >= 3 and abs(float(Tval) - 1.0) < 1e-6 and prompt == "history_of_computing") else [XL.shape[0] - 1])
            for ri in cmp_ris:
                if ri not in D_l_map or ri not in D_r_map or D_l_map[ri] is None or D_r_map[ri] is None:
                    continue
                ptag = f"r{float(radii[ri]):.3g}"
                cmp = compare_rps(D_l_map[ri], D_r_map[ri], target_rr=TARGET_RR, theiler=1, X_a=XL[ri], X_b=XR[ri])
                tag_s = f"{mkey}__{prompt}__T{Tval}__{ptag}__{lname}"
                cbase = os.path.join(suite_root, "04_creative_comparisons")

                p_diff = os.path.join(cbase, "loop_vs_replay_diff", f"{lname}_layer", f"diff_{tag_s}.png")
                save_diff_rp(cmp["R_a"], cmp["R_b"], p_diff, title=f"{mkey} | Closed-Loop vs Replay Diff (T={Tval}, {ptag}, {prompt}, {lname})", subtitle=f"Jaccard={cmp['jaccard']:.2f} LoopDET={cmp['rqa_a']['det']:.2f} ReplayDET={cmp['rqa_b']['det']:.2f}", label_a="Closed-Loop only", label_b="Replay only")
                base_rec = {"plot_id": f"lr_diff_{tag_s}", "png_relpath": os.path.relpath(p_diff, suite_root).replace("\\", "/"), "category": "loop_vs_replay_diff", "model": mkey, "is_control": ctrl, "layer": lname, "mode": "loop_vs_replay", "prompt": prompt, "temperature": str(Tval), "pert_tag": ptag, "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp["info_a"]["eps"], "N": int(XL.shape[1]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel_loop"], "jaccard": float(cmp["jaccard"]), "dist_corr": float(cmp["dist_corr"]), "crp_sync": float(cmp.get("crp_diag_sync_frac", 0.0)), "replay_det": float(cmp["rqa_b"]["det"]), "replay_lam": float(cmp["rqa_b"]["lam"]), **cmp["rqa_a"]}
                recs.append(base_rec)

                p_crp = os.path.join(cbase, "loop_vs_replay_crp", f"{lname}_layer", f"crp_{tag_s}.png")
                save_binary_rp(cmp["R_crp"], p_crp, title=f"{mkey} | Cross-RP(Loop vs Replay) (T={Tval}, {ptag}, {prompt}, {lname})", subtitle=f"CRP_DET={cmp['rqa_crp']['det']:.2f} sync={cmp['crp_diag_sync_frac']:.2f} div@{cmp['crp_diag_first_div']}", xlabel="Replay Step j", ylabel="Closed-Loop Step i")
                recs.append({**base_rec, "plot_id": f"lr_crp_{tag_s}", "png_relpath": os.path.relpath(p_crp, suite_root).replace("\\", "/"), "category": "loop_vs_replay_crp", **cmp["rqa_crp"]})

                if ri == XL.shape[0] - 1:
                    p_jrp = os.path.join(cbase, "loop_vs_replay_jrp", f"{lname}_layer", f"jrp_{tag_s}.png")
                    save_binary_rp(cmp["R_jrp"], p_jrp, title=f"{mkey} | Joint-RP(Loop & Replay) (T={Tval}, {ptag}, {lname})", subtitle=f"JRP_RR={cmp['rqa_jrp']['rr']:.3f} JRP_DET={cmp['rqa_jrp']['det']:.2f}")
                    p_cd = os.path.join(cbase, "loop_vs_replay_dist_diff", f"{lname}_layer", f"ddiff_{tag_s}.png")
                    save_continuous_rp(cmp["D_diff"], p_cd, title=f"{mkey} | Signed Dist Diff (D_loop - D_replay, T={Tval}, {ptag}, {lname})", subtitle=f"dist_corr={cmp['dist_corr']:.2f} mean|dD|={cmp['mean_abs_dist_diff']:.3f}", cmap="RdBu_r", cbar_label="D_loop - D_replay", symmetric_zero=True)
                    recs.append({**base_rec, "plot_id": f"lr_jrp_{tag_s}", "png_relpath": os.path.relpath(p_jrp, suite_root).replace("\\", "/"), "category": "loop_vs_replay_jrp", **cmp["rqa_jrp"]})
                    recs.append({**base_rec, "plot_id": f"lr_cdiff_{tag_s}", "png_relpath": os.path.relpath(p_cd, suite_root).replace("\\", "/"), "category": "loop_vs_replay_dist_diff", "threshold_method": "continuous_diff"})

            hi = XL.shape[0] - 1
            if D_l0 is not None and hi in D_l_map and D_l_map[hi] is not None:
                cmp_pu = compare_rps(D_l_map[hi], D_l0, target_rr=TARGET_RR, theiler=1, X_a=XL[hi], X_b=XL[0])
                pdir = os.path.join(suite_root, "04_creative_comparisons", "perturbed_vs_unperturbed", f"{lname}_layer")
                p_pu = os.path.join(pdir, f"softloop_diff_{mkey}__{prompt}__T{Tval}.png")
                save_diff_rp(cmp_pu["R_a"], cmp_pu["R_b"], p_pu, title=f"{mkey} | SoftLoop Pert vs Ref (T={Tval}, {prompt}, {lname})", subtitle=f"Jaccard={cmp_pu['jaccard']:.2f} dist_corr={cmp_pu['dist_corr']:.2f}", label_a="Perturbed Loop only", label_b="Unperturbed Loop only")
                recs.append({"plot_id": f"sl_pu_{mkey}_{prompt}_T{Tval}_{lname}", "png_relpath": os.path.relpath(p_pu, suite_root).replace("\\", "/"), "category": "perturbed_vs_unperturbed", "model": mkey, "is_control": ctrl, "layer": lname, "mode": "soft_loop", "prompt": prompt, "temperature": str(Tval), "pert_tag": "pert_vs_ref", "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp_pu["info_a"]["eps"], "N": int(XL.shape[1]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel_loop"], "jaccard": float(cmp_pu["jaccard"]), "dist_corr": float(cmp_pu["dist_corr"]), "crp_sync": float(cmp_pu.get("crp_diag_sync_frac", 0.0)), **cmp_pu["rqa_a"]})
        return recs, packs

    if kind == "crn_vs_ind_pair":
        dc = _safe_load_npz(task["crn_path"])
        di = _safe_load_npz(task["ind_path"])
        if dc is None or di is None:
            return [], {}
        mkey = task["model"]
        prompt = task["prompt"]
        ctrl = _is_ctrl(mkey)
        for lname, arr_k in [("first", "h_first"), ("last", "h_last")]:
            Xc = dc[arr_k][-1]
            Xi = di[arr_k][-1]
            Dc = pairwise_distance(Xc, metric="cosine", compute_dtype=np.float32)
            Di = pairwise_distance(Xi, metric="cosine", compute_dtype=np.float32)
            cmp = compare_rps(Dc, Di, target_rr=TARGET_RR, theiler=1, X_a=Xc, X_b=Xi)
            pdir = os.path.join(suite_root, "04_creative_comparisons", "crn_vs_ind", f"{lname}_layer")
            p_diff = os.path.join(pdir, f"crn_vs_ind_diff_{mkey}__{prompt}.png")
            p_crp = os.path.join(pdir, f"crn_vs_ind_crp_{mkey}__{prompt}.png")
            save_diff_rp(cmp["R_a"], cmp["R_b"], p_diff, title=f"{mkey} | CRN vs Ind Sampling Diff-RP ({prompt}, {lname})", subtitle=f"Jaccard={cmp['jaccard']:.2f} CRN_DET={cmp['rqa_a']['det']:.2f} Ind_DET={cmp['rqa_b']['det']:.2f}", label_a="CRN only", label_b="Independent only")
            save_binary_rp(cmp["R_crp"], p_crp, title=f"{mkey} | CRN vs Ind Cross-RP ({prompt}, {lname})", subtitle=f"CRP_DET={cmp['rqa_crp']['det']:.2f} dist_corr={cmp['dist_corr']:.2f}", xlabel="Independent Step j", ylabel="CRN Step i")
            recs.append({"plot_id": f"crn_ind_{mkey}_{prompt}_{lname}", "png_relpath": os.path.relpath(p_diff, suite_root).replace("\\", "/"), "category": "crn_vs_ind", "model": mkey, "is_control": ctrl, "layer": lname, "mode": "crn_vs_ind", "prompt": prompt, "temperature": "1.0", "pert_tag": "pert_last", "metric": "cosine", "threshold_method": "quantile_rr0.05", "target_rr": TARGET_RR, "eps": cmp["info_a"]["eps"], "N": int(Xc.shape[0]), "has_loop": False, "loop_onset": -1, "loop_period": -1, "source_file": task["rel_crn"], "jaccard": float(cmp["jaccard"]), "dist_corr": float(cmp["dist_corr"]), "crp_sync": float(cmp.get("crp_diag_sync_frac", 0.0)), **cmp["rqa_a"]})
        return recs, packs

    return recs, packs


def _discover_tasks(only_local: bool, only_extracted: bool, suite_root: str, ext_root: str) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    res_dir = os.path.join(REPO_ROOT, "results")

    if not only_extracted:
        for model_dir, mlabel in [("ds14", "DeepSeek-14B"), ("phi4", "Phi-4-14B"), ("qwen314", "Qwen3-14B"), ("qwen35", "Qwen3.5-9B")]:
            d2_dir = os.path.join(REPO_ROOT, "results_big", model_dir, "d2")
            for idx, nf in enumerate(sorted(glob.glob(os.path.join(d2_dir, "dist_*_h_last.npy")))):
                bn = os.path.basename(nf).replace("dist_", "").replace("_h_last.npy", "")
                tasks.append({"kind": "spark_npy", "path": nf, "rel": os.path.relpath(nf, REPO_ROOT), "model": mlabel, "prompt": bn, "stem": f"{model_dir}__{bn}", "idx": idx})

        for mdir in sorted(glob.glob(os.path.join(res_dir, "local_data", "dim", "*"))):
            af = os.path.join(mdir, "acts.npz")
            if os.path.exists(af):
                tasks.append({"kind": "dim_acts", "path": af, "rel": os.path.relpath(af, REPO_ROOT), "model": os.path.basename(mdir)})

        for mf in sorted(glob.glob(os.path.join(res_dir, "local_data", "margins", "w*.npz"))):
            wn = os.path.splitext(os.path.basename(mf))[0]
            tasks.append({"kind": "local_single_hfirst", "path": mf, "rel": os.path.relpath(mf, REPO_ROOT), "subdir": "window_law", "stem": f"ds15__{wn}", "title": f"ds15 | AR Attention Window {wn} | Layer 1", "model": "ds15", "mode": "ar_window", "prompt": wn, "layer_label": "first"})

        for mdir in ["ds15", "qwen25_3b", "randqwen"]:
            for sf in sorted(glob.glob(os.path.join(res_dir, "softloop_states", mdir, "T*", "softloop.npz"))):
                Tlbl = os.path.basename(os.path.dirname(sf))
                subdir = os.path.join("controls", mdir) if _is_ctrl(mdir) else os.path.join("soft_loop_3000", mdir)
                tasks.append({"kind": "local_single_hlast", "path": sf, "rel": os.path.relpath(sf, REPO_ROOT), "subdir": subdir, "stem": f"{mdir}__{Tlbl}__s3000", "title": f"{mdir} | Soft-Loop {Tlbl} (3000 steps) | Layer Last", "model": mdir, "mode": "soft_loop", "prompt": "interstellar", "T": Tlbl, "fan": (Tlbl in ("T0.5", "T1.0")), "cont": (Tlbl == "T1.0")})

        for pf in sorted(glob.glob(os.path.join(res_dir, "softloop_states", "_pt", "*.npz"))):
            bn = os.path.splitext(os.path.basename(pf))[0]
            mkey = "qwen25_3b" if "qwen25" in bn else ("randqwen" if "randqwen" in bn else "ds15")
            subdir = os.path.join("controls", mkey) if _is_ctrl(mkey) else os.path.join("soft_loop_3000", "_pt")
            tasks.append({"kind": "local_single_hlast", "path": pf, "rel": os.path.relpath(pf, REPO_ROOT), "subdir": subdir, "stem": bn, "title": f"{bn} | Soft-Loop 3000 State | Layer Last", "model": mkey, "mode": "soft_loop", "prompt": "p0", "T": bn.split("_T")[-1] if "_T" in bn else "1.0"})

        for bdir, mlabel in [("ds14", "DeepSeek-14B"), ("qwen35_9b", "Qwen3.5-9B")]:
            for sf in sorted(glob.glob(os.path.join(REPO_ROOT, "results_big", "softloop", bdir, "T*", "softloop.npz"))):
                Tlbl = os.path.basename(os.path.dirname(sf))
                tasks.append({"kind": "local_single_hfirst", "path": sf, "rel": os.path.relpath(sf, REPO_ROOT), "subdir": os.path.join("spark_softloop_emb", bdir), "stem": f"{bdir}__{Tlbl}__eref", "title": f"{mlabel} | Soft-Loop {Tlbl} Input Emb (e_ref, L0)", "model": mlabel, "mode": "soft_loop_emb", "prompt": "interstellar", "T": Tlbl, "layer_label": "layer0_emb"})

        for lf in sorted(glob.glob(os.path.join(res_dir, "longtf", "*", "a1.npz"))):
            mname = os.path.basename(os.path.dirname(lf))
            tasks.append({"kind": "tf_tangent_residual", "path": lf, "rel": os.path.relpath(lf, REPO_ROOT), "model": mname})

        for llf in sorted(glob.glob(os.path.join(res_dir, "local_data", "long_last", "*.npz"))):
            bn = os.path.splitext(os.path.basename(llf))[0]
            tasks.append({"kind": "local_single_hlast", "path": llf, "rel": os.path.relpath(llf, REPO_ROOT), "subdir": os.path.join("ar_long_last", "ds15"), "stem": f"ds15__{bn}", "title": f"ds15 | AR Free-Run | {bn} | Layer Last", "model": "ds15", "mode": "ar_greedy", "prompt": bn, "fan": (bn in ("interstellar_travel", "cybersecurity")), "cont": (bn in ("interstellar_travel", "cybersecurity"))})

    if not only_local and os.path.exists(ext_root):
        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "ar_existing", "*", "*", "*.npz")))):
            parts = os.path.relpath(f, os.path.join(ext_root, "ar_existing")).split(os.sep)
            mkey, subcat, stem = parts[0], parts[1], os.path.splitext(parts[2])[0]
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "ar_free_run", "mode": "ar_greedy", "prompt": stem, "stem": f"{subcat}__{stem}", "creative": (idx % 6 == 0)})

        for idx, f in enumerate(sorted(glob.glob(os.path.join(ext_root, "pecs_ds15", "*.npz")))):
            stem = os.path.splitext(os.path.basename(f))[0]
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": "ds15", "bucket": "ar_pecs", "mode": "ar_pecs", "prompt": stem, "stem": f"pecs__{stem}", "creative": (idx < 4)})

        for f in sorted(glob.glob(os.path.join(ext_root, "tf_existing", "*.npz"))):
            mkey = os.path.basename(f).replace("_longtf.npz", "")
            tasks.append({"kind": "extracted_tf", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey})

        seen_soft = 0
        for f in sorted(glob.glob(os.path.join(ext_root, "softloop_existing", "*", "*.npz"))):
            mkey = os.path.basename(os.path.dirname(f))
            bn = os.path.splitext(os.path.basename(f))[0]
            if ("__k3__" in bn or "__k4__" in bn or "__k2__" in bn) and not _is_ctrl(mkey):
                continue
            if "pprompts" in bn and ("T0.1" in bn or "T0.3" in bn):
                continue
            seen_soft += 1
            bucket = "sampling_crn_ind" if ("crn_" in bn or "ind_" in bn) else ("replay" if "replay" in bn else "soft_loop")
            tasks.append({"kind": "extracted_single", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": bucket, "mode": bucket, "prompt": bn, "stem": bn, "creative": ("long3000" in bn or ("T1.0" in bn and "longloop__" in bn))})

        for f in sorted(glob.glob(os.path.join(ext_root, "paired_ar", "*", "*.npz"))):
            mkey = os.path.basename(os.path.dirname(f))
            prompt = os.path.splitext(os.path.basename(f))[0]
            tasks.append({"kind": "extracted_paired_ar_or_samp", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "ar_free_run", "mode": "free_run_ar", "prompt": prompt})

        samp_pairs: Dict[Tuple[str, str], Dict[str, str]] = {}
        for f in sorted(glob.glob(os.path.join(ext_root, "paired_sampling", "*", "*.npz"))):
            mkey = os.path.basename(os.path.dirname(f))
            bn = os.path.splitext(os.path.basename(f))[0]
            prompt, smode = bn.rsplit("__", 1)
            tasks.append({"kind": "extracted_paired_ar_or_samp", "path": f, "rel": os.path.relpath(f, ext_root), "model": mkey, "bucket": "sampling_crn_ind", "mode": smode, "prompt": prompt})
            samp_pairs.setdefault((mkey, prompt), {})[smode] = f

        for (mkey, prompt), dpair in sorted(samp_pairs.items()):
            if "crn" in dpair and "ind" in dpair:
                tasks.append({"kind": "crn_vs_ind_pair", "model": mkey, "prompt": prompt, "crn_path": dpair["crn"], "ind_path": dpair["ind"], "rel_crn": os.path.relpath(dpair["crn"], ext_root)})

        for lf in sorted(glob.glob(os.path.join(ext_root, "paired_loop_replay", "*", "*__loop.npz"))):
            rf = lf.replace("__loop.npz", "__replay.npz")
            if not os.path.exists(rf):
                continue
            mkey = os.path.basename(os.path.dirname(lf))
            bn = os.path.splitext(os.path.basename(lf))[0].replace("__loop", "")
            prompt, tpart = bn.rsplit("__T", 1)
            tasks.append({"kind": "paired_loop_replay", "loop_path": lf, "replay_path": rf, "rel_loop": os.path.relpath(lf, ext_root), "rel_replay": os.path.relpath(rf, ext_root), "model": mkey, "prompt": prompt, "T": tpart})

    for t in tasks:
        t["suite_root"] = suite_root
    return tasks


def curate_remarkable(records: List[Dict[str, Any]], suite_root: str = SUITE_ROOT, target_max: int = 80) -> List[Dict[str, Any]]:
    cur_dir = os.path.join(suite_root, "05_remarkable_curated")
    if os.path.exists(cur_dir):
        shutil.rmtree(cur_dir)
    os.makedirs(cur_dir, exist_ok=True)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "01_chaotic_ar": [],
        "02_loop_and_truncated": [],
        "03_softloop_regimes": [],
        "04_loop_vs_replay": [],
        "05_perturbed_vs_ref": [],
        "06_controls": [],
        "07_spark_big": [],
        "08_first_vs_last": [],
    }
    for r in records:
        cat = r["category"]
        if cat == "truncated_pre_loop":
            buckets["02_loop_and_truncated"].append(r)
        elif cat in ("loop_vs_replay_diff", "loop_vs_replay_crp", "loop_vs_replay_jrp", "loop_vs_replay_dist_diff"):
            buckets["04_loop_vs_replay"].append(r)
        elif cat in ("perturbed_vs_unperturbed", "crn_vs_ind"):
            buckets["05_perturbed_vs_ref"].append(r)
        elif cat == "first_vs_last_diff":
            buckets["08_first_vs_last"].append(r)
        elif r["model"] in ("DeepSeek-14B", "Phi-4-14B", "Qwen3-14B", "Qwen3.5-9B"):
            buckets["07_spark_big"].append(r)
        elif r["is_control"]:
            buckets["06_controls"].append(r)
        elif any(tok in r["mode"] for tok in ("soft", "loop", "replay", "crn", "ind", "teacher", "tf")):
            buckets["03_softloop_regimes"].append(r)
        else:
            buckets["01_chaotic_ar"].append(r)

    chosen: List[Dict[str, Any]] = []
    per_bucket = max(6, target_max // len(buckets))
    for bname, items in buckets.items():
        if not items:
            continue
        seen_sig = set()
        items_sorted = sorted(items, key=lambda x: (x.get("layer", ""), x.get("model", ""), -abs(float(x.get("det", 0.0) or 0.0) - 0.5)))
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
    ap.add_argument("--out-root", default=SUITE_ROOT)
    ap.add_argument("--extracted-root", default=EXTRACTED_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.clean:
        for sub in ("01_first_layer", "02_last_layer", "03_truncated_pre_loop", "04_creative_comparisons", "05_remarkable_curated", "06_data_for_pdf"):
            p = os.path.join(args.out_root, sub)
            if os.path.exists(p):
                shutil.rmtree(p)

    tasks = _discover_tasks(only_local=args.only_local, only_extracted=args.only_extracted, suite_root=args.out_root, ext_root=args.extracted_root)
    print(f"[rp_generate_all] Discovered {len(tasks)} tasks -> out={args.out_root} (workers={args.workers})", flush=True)

    all_records: List[Dict[str, Any]] = []
    pack_store: Dict[str, np.ndarray] = {}
    pack_meta: Dict[str, List[int]] = {}

    if args.workers <= 1:
        for i, t in enumerate(tasks):
            sub_recs, packs = _process_unit(t)
            all_records.extend(sub_recs)
            for k, (arr, shp, _) in packs.items():
                pack_store[k] = arr
                pack_meta[k] = list(shp)
            if (i + 1) % 25 == 0 or (i + 1) == len(tasks):
                print(f"  progress {i + 1}/{len(tasks)} -> {len(all_records)} plots ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (sub_recs, packs) in enumerate(ex.map(_process_unit, tasks)):
                all_records.extend(sub_recs)
                for k, (arr, shp, _) in packs.items():
                    pack_store[k] = arr
                    pack_meta[k] = list(shp)
                if (i + 1) % 25 == 0 or (i + 1) == len(tasks):
                    print(f"  progress {i + 1}/{len(tasks)} -> {len(all_records)} plots ({time.perf_counter() - t0:.1f}s)", flush=True)

    curated = curate_remarkable(all_records, suite_root=args.out_root, target_max=80)

    data_dir = os.path.join(args.out_root, "06_data_for_pdf")
    os.makedirs(data_dir, exist_ok=True)
    if all_records:
        all_keys = sorted({k for r in all_records for k in r.keys()})
        with open(os.path.join(data_dir, "rp_catalog.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            for r in all_records:
                w.writerow({k: r.get(k, "") for k in all_keys})
    with open(os.path.join(data_dir, "rp_catalog.json"), "w", encoding="utf-8") as f:
        json.dump({"n_plots": len(all_records), "n_curated": len(curated), "pack_shapes": pack_meta, "records": all_records, "curated": curated}, f, indent=2)
    if pack_store:
        np.savez_compressed(os.path.join(data_dir, "rp_packed_cache.npz"), **pack_store)

    print(f"[rp_generate_all] DONE in {time.perf_counter() - t0:.1f}s: {len(all_records)} PNGs, {len(curated)} curated copies.", flush=True)


if __name__ == "__main__":
    main()
