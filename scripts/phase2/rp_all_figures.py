#!/usr/bin/env python3
"""Render individual recurrence plots for every unique phase-2 trajectory.

The phase-2 tree contains many duplicates: k1..k8 chunks, rsweep multipliers,
and replay runs that reuse the same `e_ref` as their reference run.  This
script keeps one representative per (model, prompt, temperature, feedback,
steps) and renders an RP for each saved hidden-state layer.

Run on x11 / spark with the interpreter that can load the models:

    python3 ~/LLM/phase2_all_make.py --host x11 --models ds15 mamba pythia randqwen
    ~/LLM/venv_tf/bin/python ~/LLM/phase2_all_make.py --host x11 --models qwen25 qwen34 phi
    ~/LLM/venv311/bin/python ~/LLM/phase2_all_make.py --host x11 --models qwen35
    ~/LLM/venv5/bin/python ~/LLM/phase2_all_make.py --host spark
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.expanduser("~/LLM")
REPO = os.path.join(ROOT, "chaos_llm_2026")
sys.path.insert(0, os.path.join(REPO, "src"))

CACHE = os.path.join(ROOT, "rp_phase2_all_cache")
OUT = os.path.join(ROOT, "rp_phase2_all_2026-12-15")
RR = 0.05
THEILER = 1
MAX_RENDER_DIM = 1000

MODELS = {
    "ds15": dict(path=os.path.join(ROOT, "models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B"), dtype="float32", name="DeepSeek-1.5B"),
    "qwen25": dict(path=os.path.join(ROOT, "models--Qwen--Qwen2.5-3B-Instruct"), dtype="float16", name="Qwen2.5-3B"),
    "qwen34": dict(path=os.path.join(ROOT, "models--Qwen--Qwen3-4B-Instruct-2507"), dtype="float16", name="Qwen3-4B"),
    "qwen35": dict(path=os.path.join(ROOT, "models--Qwen--Qwen3.5-2B"), dtype="float32", name="Qwen3.5-2B"),
    "phi": dict(path=os.path.join(ROOT, "models--microsoft--Phi-4-mini-instruct"), dtype="float16", name="Phi-4-mini"),
    "mamba": dict(path=os.path.join(ROOT, "models--state-spaces--mamba-130m-hf"), dtype="float32", name="Mamba-130M"),
    "pythia": dict(path=os.path.join(ROOT, "models--EleutherAI--pythia-410m"), dtype="float32", name="Pythia-410M"),
    "randqwen": dict(path=os.path.join(ROOT, "models--randqwen-g1.0"), dtype="float32", name="randQwen"),
    "ds14": dict(path="/home/grego/LLM/models/DeepSeek-R1-Distill-Qwen-14B", dtype="float16", name="DeepSeek-14B"),
    "qwen314": dict(path="/home/grego/LLM/models/Qwen3-14B", dtype="float16", name="Qwen3-14B"),
    "qwen35_9b": dict(path="/home/grego/LLM/models/Qwen3.5-9B", dtype="float16", name="Qwen3.5-9B"),
    "phi4": dict(path="/home/grego/LLM/models/phi-4", dtype="float16", name="Phi-4"),
}

MODE_LABEL = {
    "loop": "closed loop",
    "argmax": "greedy decoding",
    "crn": "CRN sampling",
    "sample_ind": "sampled feedback",
}


def classify(rel):
    """Return (tag, p, kind, m, temp, mode, k) for a run directory."""
    parts = rel.replace("\\", "/").split("/")
    tag, p = parts[0], parts[1]
    k, mode, temp = parts[-1], parts[-2], parts[-3].lstrip("T")
    extra = parts[2:-3]
    kind = m = None
    if extra:
        if extra[0] == "rsweep":
            kind, m = "rsweep", extra[1]
        elif extra[0] in ("long3000", "k512", "depth"):
            kind = extra[0]
        else:
            kind = "other"
    return tag, p, kind, m, temp, mode, k


def select_runs():
    runs = []
    seen = {}
    for path in glob.glob(os.path.join(REPO, "results", "phase2", "**", "softloop.npz"), recursive=True):
        rel = os.path.dirname(os.path.relpath(path, os.path.join(REPO, "results", "phase2")))
        tag, p, kind, m, temp, mode, k = classify(rel)
        if k != "k1" or kind in ("depth", "other"):
            continue
        if mode.startswith("replay"):
            continue  # replay_* reuses the reference e_ref
        if mode not in ("loop", "argmax", "crn", "sample_ind"):
            continue
        meta = json.load(open(os.path.join(os.path.dirname(path), "meta.json")))
        steps = int(meta.get("steps", 1600))
        key = (tag, p, temp, mode, steps)
        prio = 0 if kind is None else (1 if kind == "k512" else (2 if kind == "rsweep" else 0))
        mval = 0.0
        if kind == "rsweep":
            try:
                mval = float(m.lstrip("m"))
            except ValueError:
                mval = 999.0
        cand = dict(rel=rel, tag=tag, p=p, temp=temp, mode=mode, steps=steps,
                    layers=list(meta.get("layers", [])), prio=prio, mval=mval,
                    prompt_index=int(meta.get("prompt_index", 0)))
        old = seen.get(key)
        if old is None or (prio, mval) < (old["prio"], old["mval"]):
            seen[key] = cand
    return sorted(seen.values(), key=lambda r: (r["tag"], r["p"], r["temp"], r["mode"], r["steps"]))


def downsample_or(R, max_dim=MAX_RENDER_DIM):
    n, m = R.shape
    if n <= max_dim and m <= max_dim:
        return np.asarray(R, dtype=bool)
    s = int(np.ceil(max(n, m) / max_dim))
    h, w = (n // s) * s, (m // s) * s
    return np.any(np.asarray(R, dtype=bool)[:h, :w].reshape(n // s, s, m // s, s), axis=(1, 3))


def render(R, title, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#111111",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    n, m = R.shape
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.135, top=0.895)
    ax.imshow(downsample_or(R).astype(np.uint8), cmap="binary", vmin=0, vmax=1,
              origin="lower", aspect="equal", interpolation="nearest", resample=False,
              extent=(0.5, m + 0.5, 0.5, n + 0.5))
    ax.set_xlim(0.5, m + 0.5)
    ax.set_ylim(0.5, n + 0.5)
    ax.set_xticks([1, m])
    ax.set_yticks([1, n])
    ax.set_xticklabels(["1", str(m)])
    ax.set_yticklabels(["1", str(n)])
    ax.tick_params(labelsize=9.7, width=0.6, length=3.0, pad=2.5)
    ax.set_xlabel("Step $j$", fontsize=10.6, labelpad=3)
    ax.set_ylabel("Step $i$", fontsize=10.6, labelpad=3)
    ax.set_title(title, fontsize=10.0, pad=6)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="x11")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    figdir = os.path.join(OUT, "figures")
    os.makedirs(figdir, exist_ok=True)

    all_runs = select_runs()
    models = args.models or sorted(set(r["tag"] for r in all_runs))
    runs = [r for r in all_runs if r["tag"] in models]
    print(f"{args.host}: {len(all_runs)} unique runs total, {len(runs)} for {models}", flush=True)
    if args.list:
        for r in runs:
            print(" ", r["rel"], r["steps"], r["layers"])
        return

    import torch
    from chaos_llm.protocol import load_model
    from chaos_llm.rp.metrics import compute_rqa, pairwise_distance, threshold_matrix

    metrics_path = os.path.join(OUT, f"metrics_{args.host}.csv")
    rows = []

    for mk in models:
        todo = [r for r in runs if r["tag"] == mk]
        if not todo:
            continue
        todo = [r for r in todo if args.force or any(
            not os.path.isfile(os.path.join(figdir, f"{r['tag']}__{r['p']}__T{r['temp']}__{r['mode']}__N{r['steps']}__L{l:02d}.png"))
            for l in r["layers"])]
        if not todo:
            print(f"[{mk}] all figures exist", flush=True)
            continue
        spec = MODELS[mk]
        print(f"\n== {mk}: {len(todo)} runs ==", flush=True)
        t0 = time.time()
        model, tok, path = load_model(spec["path"], dtype=spec["dtype"])
        emb = model.get_input_embeddings().weight
        print(f"loaded {mk} in {time.time()-t0:.0f}s", flush=True)

        for r in todo:
            t1 = time.time()
            d = os.path.join(REPO, "results", "phase2", r["rel"])
            with np.load(os.path.join(d, "softloop.npz")) as z:
                pids = np.asarray(z["prompt_ids"][0], dtype=np.int64)
                e_ref = np.asarray(z["e_ref"], dtype=np.float32)
            P, T = len(pids), e_ref.shape[0]
            layers = [int(x) for x in r["layers"]]

            runid = f"{r['tag']}__{r['p']}__T{r['temp']}__{r['mode']}__N{r['steps']}"
            cache_path = os.path.join(CACHE, runid + ".npz")
            if os.path.isfile(cache_path) and not args.force:
                with np.load(cache_path) as z:
                    hs = {int(k.split("_")[1]): z[k].astype(np.float32) for k in z.files if k.startswith("h_")}
            else:
                with torch.no_grad():
                    pids_t = torch.as_tensor(pids, device="cuda")[None]
                    e = torch.as_tensor(e_ref, device="cuda").to(emb.dtype)
                    x = torch.cat([model.get_input_embeddings()(pids_t)[0], e], 0)[None]
                    out = model(inputs_embeds=x, output_hidden_states=True, use_cache=False)
                    hs = {}
                    for l in layers:
                        hs[l] = out.hidden_states[l][0, P:P + T].float().cpu().numpy()
                    del out
                    torch.cuda.empty_cache()
                np.savez(cache_path, **{f"h_{l:03d}": h.astype(np.float16) for l, h in hs.items()},
                         layers=np.asarray(layers), meta_json=np.array(json.dumps(r)))

            for l in layers:
                h = hs[l]
                D = pairwise_distance(h, metric="cosine", compute_dtype=np.float32)
                R, info = threshold_matrix(D, target_rr=RR, method="quantile", theiler=THEILER)
                try:
                    m = compute_rqa(R, theiler=THEILER, symmetric=True)
                except Exception:
                    m = dict(det=np.nan, lam=np.nan, tt=np.nan)
                title = f"{spec['name']} — {MODE_LABEL[r['mode']]} · L{l}"
                png = os.path.join(figdir, f"{runid}__L{l:02d}.png")
                render(R, title, png)
                row = dict(host=args.host, model=mk, model_name=spec["name"], prompt=r["p"],
                           temp=r["temp"], mode=r["mode"], steps=T, layer=l, n=int(R.shape[0]),
                           rr=round(float(R.mean()), 5), det=round(float(m.get("det", np.nan)), 5),
                           lam=round(float(m.get("lam", np.nan)), 5), tt=round(float(m.get("tt", np.nan)), 5),
                           black=round(float(R.mean()), 5), source=r["rel"], png=os.path.basename(png))
                rows.append(row)
                print(f"  {runid} L{l:02d} DET={row['det']:.3f} LAM={row['lam']:.3f} "
                      f"TT={row['tt']:.1f} ({time.time()-t1:.1f}s)", flush=True)
            hs.clear()
        del model
        torch.cuda.empty_cache()

    # merge metrics rows for this host
    old = []
    if os.path.isfile(metrics_path):
        old = list(csv.DictReader(open(metrics_path, encoding="utf-8")))
    keyf = lambda x: (x["model"], x["prompt"], x["temp"], x["mode"], str(x["steps"]), str(x["layer"]))
    merged = {keyf(x): x for x in old}
    merged.update({keyf(x): x for x in rows})
    fields = ["host", "model", "model_name", "prompt", "temp", "mode", "steps", "layer", "n",
              "rr", "det", "lam", "tt", "black", "source", "png"]
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(merged.values(), key=lambda x: keyf(x)))
    print(f"wrote {metrics_path} ({len(merged)} rows)", flush=True)


if __name__ == "__main__":
    main()
