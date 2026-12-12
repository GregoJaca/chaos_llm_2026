"""Layer-0 RQA for every trajectory, joined to the existing last-layer RQA."""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "/tmp/rp_engine")
from chaos_llm.rp.metrics import compute_rqa, pairwise_distance, threshold_matrix  # noqa: E402

ROOT = "/u0/grego/LLM/rp_extracted"
RESULTS = "/u0/grego/LLM/chaos_llm_2026/results"
OUT = "/u0/grego/LLM/rp_paper_analysis/rqa_layer0_last_rr003.csv"
LAST_CSV = "/u0/grego/LLM/rp_paper_analysis/rqa_rr003.csv"
RR = 0.03

MODEL_DIRS = {
    "ds15": "/u0/grego/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B",
    "qwen25": "/u0/grego/LLM/models--Qwen--Qwen2.5-3B-Instruct",
    "qwen34": "/u0/grego/LLM/models--Qwen--Qwen3-4B-Instruct-2507",
    "qwen35": "/u0/grego/LLM/models--Qwen--Qwen3.5-2B",
    "phi": "/u0/grego/LLM/models--microsoft--Phi-4-mini-instruct",
    "mamba130": "/u0/grego/LLM/models--state-spaces--mamba-130m-hf",
    "mamba370": "/u0/grego/LLM/models--state-spaces--mamba-370m-hf",
    "mamba790": "/u0/grego/LLM/models--state-spaces--mamba-790m-hf",
    "pythia410": "/u0/grego/LLM/models--EleutherAI--pythia-410m",
    "pythia410_step0": "/u0/grego/LLM/models--EleutherAI--pythia-410m-step0",
    "randqwen_g0.35": "/u0/grego/LLM/models--randqwen-g0.35",
    "randqwen_g1.0": "/u0/grego/LLM/models--randqwen-g1.0",
    "randqwen_g4.0": "/u0/grego/LLM/models--randqwen-g4.0",
}
EMB_KEYS = ["model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
            "backbone.embeddings.weight", "gpt_neox.embed_in.weight"]


def find_snapshot(root):
    snaps = glob.glob(os.path.join(root, "snapshots", "*"))
    return sorted(snaps)[-1] if snaps else root


def load_embedding(name):
    snap = find_snapshot(MODEL_DIRS[name])
    idx = os.path.join(snap, "model.safetensors.index.json")
    single = os.path.join(snap, "model.safetensors")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        for key in EMB_KEYS:
            if key in wm:
                with safe_open(os.path.join(snap, wm[key]), framework="pt", device="cpu") as sf:
                    return sf.get_tensor(key).to(torch.float16)
    if os.path.exists(single):
        with safe_open(single, framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            for key in EMB_KEYS:
                if key in keys:
                    return sf.get_tensor(key).to(torch.float16)
    raise KeyError(name)


def meta_of(d):
    try:
        raw = d["meta_json"]
        return json.loads(str(raw.item())) if raw.shape == () else {}
    except Exception:
        return {}


def emb(W, ids):
    return W[torch.as_tensor(np.asarray(ids, dtype=np.int64), dtype=torch.long)].numpy()


def layer0_for(W, d, meta, T):
    p = np.asarray(d["prompt_ids"], dtype=np.int64).ravel()
    if "e_ref" in d:
        e = np.asarray(d["e_ref"], dtype=np.float16)[:T]
        return np.concatenate([emb(W, [p[-1]]), e[:-1]], axis=0)
    src = str(meta.get("source", "")).replace("\\", "/")
    src_path = os.path.join(RESULTS, src, "softloop.npz")
    if src and os.path.exists(src_path):
        s = np.load(src_path, allow_pickle=True)
        if "e_ref" in s.files:
            e = np.asarray(s["e_ref"], dtype=np.float16)[:T]
            return np.concatenate([emb(W, [p[-1]]), e[:-1]], axis=0)
    for key in ("fed_ids", "gen_ids", "greedy_ids"):
        if key in d.files:
            ids = np.asarray(d[key])
            if ids.ndim == 2:
                ids = ids[0]
            ids = ids.ravel()[:T]
            seq = np.concatenate([p, ids[:-1]])
            return emb(W, seq)[p.size - 1: p.size - 1 + T]
    return None


def main():
    last = {}
    for r in csv.DictReader(open(LAST_CSV, encoding="utf-8")):
        if r["layer"] == "last":
            last[r["relpath"]] = r
    files = sorted(glob.glob(os.path.join(ROOT, "**", "*.npz"), recursive=True))
    grouped = defaultdict(list)
    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        if "h_last" not in d.files or "prompt_ids" not in d.files:
            continue
        grouped[str(meta_of(d).get("model", "?"))].append(f)
    rows = []
    for model in sorted(grouped):
        if model not in MODEL_DIRS:
            continue
        print(f"=== {model}: {len(grouped[model])}", flush=True)
        W = load_embedding(model)
        for f in grouped[model]:
            d = np.load(f, allow_pickle=True)
            meta = meta_of(d)
            rel = os.path.relpath(f, ROOT).replace("\\", "/")
            hl = d["h_last"]
            if hl.ndim == 3:
                hl = hl[0]
            T = int(hl.shape[0])
            h0 = layer0_for(W, d, meta, T)
            if h0 is None or h0.shape[0] != T:
                print("SKIP", rel, None if h0 is None else h0.shape, flush=True)
                continue
            X = np.asarray(h0, dtype=np.float32)
            D = pairwise_distance(X, metric="cosine", compute_dtype=np.float32)
            R, info = threshold_matrix(D, target_rr=RR, method="quantile", theiler=1)
            m = compute_rqa(R, theiler=1, symmetric=True)
            rows.append(dict(
                relpath=rel, model=model, mode=str(meta.get("mode", "")),
                prompt=str(meta.get("prompt", meta.get("source", ""))),
                T=T, N=T, layer="layer0", eps=float(info["eps"]), rr=float(m["rr"]),
                det=float(m["det"]), lam=float(m["lam"]), tt=float(m["tt"]),
                l_mean=float(m["l_mean"]), l_max=float(m["l_max"]),
                entr=float(m["entr"]), n_diag=int(m["n_diag_lines"]),
            ))
        del W
    # append last-layer rows from the canonical table
    fields = list(next(iter(last.values())).keys())
    out = rows + [last[r["relpath"]] for r in rows if r["relpath"] in last]
    out.sort(key=lambda r: (r["relpath"], 0 if r["layer"] == "layer0" else 1))
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print("wrote", OUT, len(rows), "layer0 +", len(out) - len(rows), "last")


if __name__ == "__main__":
    main()
