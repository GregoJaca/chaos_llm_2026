"""Fast GPU extraction on x11 for extra D2 experiments:
1) Multi-prompt Teacher-Forced (8 models x 3 prompts, N=1000, ref + r=0.01, 0.3)
2) Multi-perturbation Pooling Ensembles (ds15 & qwen25: K=16 dirs across TF, AR, SoftLoop, Replay)
3) Long 5000-token single trajectories (ds15 AR & SoftLoop, qwen25 SoftLoop, randqwen SoftLoop)
4) 10-prompt Teacher-Forced set for ds15 (for independent-prompt vs perturbed-ensemble pooling)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (SRC_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from chaos_llm.protocol import load_model
from chaos_llm.run_softloop import sparse_simplex
from rp_extract_x11 import (
    MODELS,
    PROMPTS_FALLBACK,
    _save_npz,
    forward_tokens_first_last,
    run_softloop_states,
)


EXTRA_PROMPTS = {
    "childhood": "Examine how childhood experiences shape personality development. Discuss family environment, education, friendships, and significant life events.",
    "future_of_work": "Describe how the future of work is changing. Discuss remote work, automation, the gig economy, and the impact of artificial intelligence on jobs and skills.",
    "great_emu_war": "Tell the story of the Great Emu War in Western Australia in 1932. Describe the background, the military operation itself, and its outcome.",
    "healthy_habits": "Explain the evidence base for healthy daily habits. Cover sleep, exercise, nutrition, stress management, and social connection.",
    "personal_finance": "Explain the foundations of personal finance. Cover budgeting, emergency funds, debt management, investing, compound interest, and retirement accounts.",
    "quantum_consciousness": "Review the proposed connections between quantum mechanics and consciousness. Describe the main theories and standard objections from neuroscience and physics.",
    "remote_work": "Analyze the rise of remote work. Discuss productivity evidence, collaboration tools, company policies, hybrid models, and effects on cities and worker wellbeing.",
    "robot_friendship": "Discuss human-robot relationships and whether people can form genuine friendships with robots. Cover attachment research, care robots, and ethical questions.",
    "smartphones": "Analyze the effects of smartphones on society. Cover attention, education, mental health, social interaction, and persuasive technology.",
    "transformers": "Explain the Transformer architecture in depth. Cover self-attention, multi-head attention, positional encodings, layer normalization, and residual connections.",
}


def _get_prompt_text(name: str) -> str:
    if name in PROMPTS_FALLBACK:
        return PROMPTS_FALLBACK[name]
    return EXTRA_PROMPTS[name]


@torch.no_grad()
def _generate_greedy_ids(model: Any, pids: np.ndarray, steps: int) -> np.ndarray:
    res = run_softloop_states(model, pids, steps=steps, temperature=1.0, mode="argmax", radii=(0.0,), seed=1)
    return res["fed_ids"][0]


@torch.no_grad()
def _tf_ensemble(
    model: Any,
    pids: np.ndarray,
    gids: np.ndarray,
    radius: float,
    k_dirs: int,
    seed: int = 101,
    batch_chunk: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Teacher-Forced with row 0 = unperturbed and rows 1..k_dirs perturbed at norm `radius`."""
    emb_fn = model.get_input_embeddings()
    p = torch.as_tensor(pids, device="cuda", dtype=torch.long)
    g = torch.as_tensor(gids, device="cuda", dtype=torch.long)
    P, T = int(p.numel()), int(g.numel())
    D = int(emb_fn.weight.shape[1])

    seq = torch.cat([p, g[:-1]], dim=0).unsqueeze(0)
    E0 = emb_fn(seq).detach()  # [1, P+T-1, D]

    k_sub = min(max(16, k_dirs), P * D)
    idx_np, srows_np = sparse_simplex(k_sub, P * D, seed)

    h1_list = []
    hL_list = []

    # Row 0 (unperturbed)
    o0 = model(inputs_embeds=E0, output_hidden_states=True, use_cache=False)
    h1_list.append(o0.hidden_states[1][:, P - 1 : P - 1 + T, :].detach().to(torch.float16).cpu().numpy())
    hL_list.append(o0.hidden_states[-1][:, P - 1 : P - 1 + T, :].detach().to(torch.float16).cpu().numpy())

    # Perturbed rows in safe VRAM chunks
    for start in range(0, k_dirs, batch_chunk):
        end = min(start + batch_chunk, k_dirs)
        b = end - start
        Eb = E0.expand(b, P + T - 1, D).clone()
        for bi, di in enumerate(range(start, end)):
            flat_p = torch.zeros((P * D,), device="cuda", dtype=E0.dtype)
            vec = torch.as_tensor(srows_np[di], device="cuda", dtype=E0.dtype) * float(radius)
            idx_t = torch.as_tensor(idx_np, device="cuda", dtype=torch.long)
            flat_p[idx_t] = vec
            Eb[bi, :P, :] = Eb[bi, :P, :] + flat_p.view(P, D)
        ob = model(inputs_embeds=Eb, output_hidden_states=True, use_cache=False)
        h1_list.append(ob.hidden_states[1][:, P - 1 : P - 1 + T, :].detach().to(torch.float16).cpu().numpy())
        hL_list.append(ob.hidden_states[-1][:, P - 1 : P - 1 + T, :].detach().to(torch.float16).cpu().numpy())

    return np.concatenate(h1_list, axis=0), np.concatenate(hL_list, axis=0)


def run_model(mkey: str, out_root: str) -> None:
    cfg = MODELS[mkey]
    model, tok, _ = load_model(cfg["path"], dtype=cfg["dtype"])
    model.eval()
    L_count = int(getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 0)))
    print(f"[d2_extract_extra] loaded {mkey} layers={L_count}", flush=True)

    # 1. Multi-prompt Teacher-Forced (3 prompts x all 8 models, N=900)
    tf_prompts = ["interstellar", "cybersecurity", "history_of_computing"]
    for pname in tf_prompts:
        out_p = os.path.join(out_root, "tf_extra", mkey, f"{pname}.npz")
        if os.path.exists(out_p):
            continue
        t0 = time.time()
        paired_ar_p = os.path.join(out_root, "paired_ar", mkey, f"{pname}.npz")
        if os.path.exists(paired_ar_p):
            d_ar = np.load(paired_ar_p)
            pids = np.asarray(d_ar["prompt_ids"], dtype=np.int64).ravel()
            gids = np.asarray(d_ar["fed_ids"][0], dtype=np.int64).ravel()
        else:
            pids = np.asarray(tok(_get_prompt_text(pname), return_tensors="np")["input_ids"], dtype=np.int64).ravel()
            gids = _generate_greedy_ids(model, pids, steps=900)

        # Save ref + r=0.01 + r=0.3
        h1_a, hL_a = _tf_ensemble(model, pids, gids, radius=0.01, k_dirs=1, seed=69, batch_chunk=1)
        h1_b, hL_b = _tf_ensemble(model, pids, gids, radius=0.30, k_dirs=1, seed=70, batch_chunk=1)
        h1 = np.concatenate([h1_a, h1_b[1:]], axis=0)
        hL = np.concatenate([hL_a, hL_b[1:]], axis=0)
        _save_npz(
            out_p,
            {"h_first": h1, "h_last": hL, "prompt_ids": pids, "gen_ids": gids, "radii": np.array([0.0, 0.01, 0.3], dtype=np.float32)},
            {"model": mkey, "mode": "teacher_forced", "prompt": pname, "N": int(gids.size), "layer_first": 1, "layer_last": L_count},
        )
        print(f"  [TF-EXTRA] {mkey}/{pname} N={gids.size} ({time.time()-t0:.1f}s)", flush=True)

    # 2. 10-prompt TF set for ds15 (for independent-prompt vs perturbed-ensemble pooling)
    if mkey == "ds15":
        for pname in sorted(EXTRA_PROMPTS.keys()):
            out_p = os.path.join(out_root, "tf_extra", mkey, f"{pname}.npz")
            if os.path.exists(out_p):
                continue
            t0 = time.time()
            pids = np.asarray(tok(_get_prompt_text(pname), return_tensors="np")["input_ids"], dtype=np.int64).ravel()
            gids = _generate_greedy_ids(model, pids, steps=900)
            h1, hL = _tf_ensemble(model, pids, gids, radius=0.30, k_dirs=1, seed=69, batch_chunk=1)
            _save_npz(
                out_p,
                {"h_first": h1, "h_last": hL, "prompt_ids": pids, "gen_ids": gids, "radii": np.array([0.0, 0.3], dtype=np.float32)},
                {"model": mkey, "mode": "teacher_forced", "prompt": pname, "N": int(gids.size), "layer_first": 1, "layer_last": L_count},
            )
            print(f"  [TF-10P] ds15/{pname} N={gids.size} ({time.time()-t0:.1f}s)", flush=True)

    # 3. K=16 Perturbation Pooling Ensembles (ds15 and qwen25, prompt=interstellar, N=800)
    if mkey in ("ds15", "qwen25"):
        pname = "interstellar"
        pids = np.asarray(tok(_get_prompt_text(pname), return_tensors="np")["input_ids"], dtype=np.int64).ravel()
        gids_800 = _generate_greedy_ids(model, pids, steps=800)
        bchunk = 4 if mkey == "ds15" else 2

        for rad in (0.01, 0.30):
            out_tf = os.path.join(out_root, "pooling_ensembles", mkey, f"tf_k16_r{rad}.npz")
            if not os.path.exists(out_tf):
                t0 = time.time()
                h1, hL = _tf_ensemble(model, pids, gids_800, radius=rad, k_dirs=16, seed=2026, batch_chunk=bchunk)
                _save_npz(
                    out_tf,
                    {"h_first": h1, "h_last": hL, "prompt_ids": pids, "gen_ids": gids_800, "radius": np.float32(rad)},
                    {"model": mkey, "mode": "teacher_forced_ensemble", "prompt": pname, "K": 16, "N": 800, "r": rad},
                )
                print(f"  [POOL-TF] {mkey} r={rad} K=16 ({time.time()-t0:.1f}s)", flush=True)

        # Helper to run 16 directions in 2 batches of 8 (row 0 = ref, rows 1..8 perturbed)
        def _run_16(mode: str, rad: float, e_ref_ov: np.ndarray | None = None) -> Dict[str, Any]:
            r1 = run_softloop_states(model, pids, steps=800, temperature=1.0, mode=mode, radii=(0.0,) + (rad,) * 8, seed=301, e_ref_override=e_ref_ov)
            ov = r1["e_ref"].astype(np.float32) if (mode == "loop" and e_ref_ov is None) else e_ref_ov
            r2 = run_softloop_states(model, pids, steps=800, temperature=1.0, mode=mode, radii=(0.0,) + (rad,) * 8, seed=302, e_ref_override=ov)
            out = {
                "h_first": np.concatenate([r1["h_first"], r2["h_first"][1:]], axis=0),
                "h_last": np.concatenate([r1["h_last"], r2["h_last"][1:]], axis=0),
                "fed_ids": np.concatenate([r1["fed_ids"], r2["fed_ids"][1:]], axis=0),
                "prompt_ids": pids,
                "radius": np.float32(rad),
            }
            if "e_ref" in r1:
                out["e_ref"] = r1["e_ref"]
            return out

        for rad in (0.05, 0.30):
            out_lp = os.path.join(out_root, "pooling_ensembles", mkey, f"softloop_k16_r{rad}.npz")
            out_rp = os.path.join(out_root, "pooling_ensembles", mkey, f"replay_k16_r{rad}.npz")
            if not (os.path.exists(out_lp) and os.path.exists(out_rp)):
                t0 = time.time()
                dl = _run_16("loop", rad)
                dr = _run_16("replay", rad, e_ref_ov=dl["e_ref"].astype(np.float32))
                _save_npz(out_lp, dl, {"model": mkey, "mode": "soft_loop_ensemble", "prompt": pname, "K": 16, "N": 800, "r": rad, "T": 1.0})
                _save_npz(out_rp, dr, {"model": mkey, "mode": "replay_ensemble", "prompt": pname, "K": 16, "N": 800, "r": rad, "T": 1.0})
                print(f"  [POOL-LR] {mkey} r={rad} K=16 ({time.time()-t0:.1f}s)", flush=True)

            out_ar = os.path.join(out_root, "pooling_ensembles", mkey, f"ar_k16_r{rad}.npz")
            if not os.path.exists(out_ar):
                t0 = time.time()
                da = _run_16("argmax", rad)
                _save_npz(out_ar, da, {"model": mkey, "mode": "ar_ensemble", "prompt": pname, "K": 16, "N": 800, "r": rad})
                print(f"  [POOL-AR] {mkey} r={rad} K=16 ({time.time()-t0:.1f}s)", flush=True)

    # 4. Long 5000-token single trajectories for N-convergence testing
    long_jobs = []
    if mkey == "ds15":
        long_jobs = [("argmax", "interstellar", 5000), ("loop", "interstellar", 5000)]
    elif mkey in ("qwen25", "randqwen_g1.0"):
        long_jobs = [("loop", "interstellar", 5000)]

    for mode, pname, n_steps in long_jobs:
        out_lg = os.path.join(out_root, "long_single", f"{mkey}__{mode}__{pname}_N{n_steps}.npz")
        if os.path.exists(out_lg):
            continue
        t0 = time.time()
        pids = np.asarray(tok(_get_prompt_text(pname), return_tensors="np")["input_ids"], dtype=np.int64).ravel()
        res = run_softloop_states(model, pids, steps=n_steps, temperature=1.0, mode=mode, radii=(0.0,), seed=69)
        _save_npz(
            out_lg,
            {"h_first": res["h_first"][0], "h_last": res["h_last"][0], "fed_ids": res["fed_ids"][0], "margins": res["margins"], "prompt_ids": pids},
            {"model": mkey, "mode": mode, "prompt": pname, "N": n_steps, "T": 1.0, "layer_first": 1, "layer_last": L_count},
        )
        print(f"  [LONG-5K] {mkey} {mode} N={n_steps} ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ds15", "qwen25", "qwen34", "qwen35", "phi", "mamba130", "pythia410", "randqwen_g1.0"])
    ap.add_argument("--out-root", default="/u0/grego/LLM/rp_extracted")
    args = ap.parse_args()
    for m in args.models:
        run_model(m, args.out_root)


if __name__ == "__main__":
    main()
