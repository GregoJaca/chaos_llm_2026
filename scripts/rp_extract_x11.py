"""GPU extraction pipeline on x11 for Layer-1 (first block) and Layer-L (last block) trajectories.

Supports:
  1) verify_align: proves parallel inputs_embeds forward matches step-by-step decoding (<1e-3).
  2) extract_existing: parallel forward on existing AR (long_traj*, long4k, ctrl/*/traj),
     results_pecs, longtf (unperturbed + perturbed), and unperturbed softloop/crn/ind (e_ref).
  3) run_paired: batched step-by-step paired runs (B=3: r=0 ref + two perturbations) for:
     - Closed soft loop vs Network-only replay (same e_ref and sparse perturbation)
     - Free-run greedy AR (unperturbed vs sub-flip / post-flip perturbation)
     - CRN vs Independent sampling at T=1.0
     - Fresh multi-prompt AR trajectories for models without long_traj dirs.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chaos_llm.protocol import load_model
from chaos_llm.run_softloop import _cache_kwargs, sparse_simplex


MODELS: Dict[str, Dict[str, str]] = {
    "ds15": {"path": "/u0/grego/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B", "dtype": "float32", "longtf": "ds15", "longloop": "ds15"},
    "qwen25": {"path": "/u0/grego/LLM/models--Qwen--Qwen2.5-3B-Instruct", "dtype": "auto", "longtf": "qwen25", "longloop": "qwen25"},
    "qwen34": {"path": "/u0/grego/LLM/models--Qwen--Qwen3-4B-Instruct-2507", "dtype": "auto", "longtf": "qwen34", "longloop": "qwen34"},
    "qwen35": {"path": "/u0/grego/LLM/models--Qwen--Qwen3.5-2B", "dtype": "auto", "longtf": "qwen35", "longloop": "qwen35"},
    "phi": {"path": "/u0/grego/LLM/models--microsoft--Phi-4-mini-instruct", "dtype": "auto", "longtf": "phi", "longloop": "phi"},
    "mamba130": {"path": "/u0/grego/LLM/models--state-spaces--mamba-130m-hf", "dtype": "float32", "longtf": "mamba", "longloop": "mamba"},
    "mamba370": {"path": "/u0/grego/LLM/models--state-spaces--mamba-370m-hf", "dtype": "float32", "longtf": "", "longloop": ""},
    "mamba790": {"path": "/u0/grego/LLM/models--state-spaces--mamba-790m-hf", "dtype": "float32", "longtf": "", "longloop": ""},
    "pythia410": {"path": "/u0/grego/LLM/models--EleutherAI--pythia-410m", "dtype": "float32", "longtf": "pythia", "longloop": "pythia"},
    "pythia410_step0": {"path": "/u0/grego/LLM/models--EleutherAI--pythia-410m-step0", "dtype": "float32", "longtf": "", "longloop": ""},
    "randqwen_g0.35": {"path": "/u0/grego/LLM/models--randqwen-g0.35", "dtype": "float32", "longtf": "", "longloop": ""},
    "randqwen_g1.0": {"path": "/u0/grego/LLM/models--randqwen-g1.0", "dtype": "float32", "longtf": "randqwen", "longloop": "randqwen"},
    "randqwen_g4.0": {"path": "/u0/grego/LLM/models--randqwen-g4.0", "dtype": "float32", "longtf": "", "longloop": ""},
}


PROMPTS_FALLBACK: Dict[str, str] = {
    "interstellar": "Provide a comprehensive technical review of current and proposed propulsion systems for interstellar travel, covering chemical, nuclear thermal, nuclear electric, fusion, antimatter, and beamed-sail architectures.",
    "cybersecurity": "Write an exhaustive review of current cybersecurity threats and defense strategies. Cover threat modeling, network intrusion, cryptographic vulnerabilities, zero-trust architectures, and operational resilience.",
    "childhood": "Examine how childhood experiences shape personality development. Discuss various psychological theories, attachment styles, environmental factors, temperament, and long-term developmental outcomes.",
    "future_of_work": "Describe how the future of work is changing. Discuss remote work, automation, the gig economy, lifelong skill acquisition, organizational structure, and macroeconomic consequences.",
    "great_emu_war": "Tell the story of the Great Emu War in Western Australia in 1932. Describe the background, agricultural crisis, military deployment, tactics, public reaction, and aftermath.",
    "history_of_computing": "Provide a comprehensive history of computing from mechanical calculators to modern parallel architectures, covering conceptual breakthroughs, hardware evolution, and theoretical foundations.",
    "evolution_of_language": "Explain how human language evolved and how languages change over time. Cover sound change, grammaticalization, language contact, typology, and computational phylogenetics.",
    "climate_models": "Explain how climate models work. Cover radiative transfer, ocean and atmosphere dynamics, parameterizations, boundary conditions, validation, and ensemble uncertainty.",
}


def _is_mamba(model: Any) -> bool:
    return "mamba" in type(model).__name__.lower() or "mamba" in str(getattr(getattr(model, "config", None), "model_type", "")).lower()


def _save_npz(path: str, payload: Dict[str, Any], meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    payload["meta_json"] = np.array(json.dumps(meta))
    np.savez(tmp, **payload)
    os.replace(tmp, path)


@torch.no_grad()
def forward_tokens_first_last(
    model: Any,
    prompt_ids: np.ndarray,
    gen_ids: np.ndarray,
    pert_delta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single parallel forward pass recovering Layer-1 and Layer-L states for generated steps.

    Supports both unperturbed (`pert_delta=None`) and perturbed prompt-delta batching (`[B, P+T-1, D]`).
    """
    emb_fn = model.get_input_embeddings()
    p = torch.as_tensor(np.asarray(prompt_ids, dtype=np.int64).ravel(), device="cuda")
    g = torch.as_tensor(np.asarray(gen_ids, dtype=np.int64).ravel(), device="cuda")
    P, T = int(p.numel()), int(g.numel())
    seq = torch.cat([p, g[:-1]], dim=0).unsqueeze(0)  # [1, P+T-1]
    E0 = emb_fn(seq).detach()  # [1, L, D]
    if pert_delta is not None:
        d = torch.as_tensor(pert_delta, device="cuda", dtype=E0.dtype)
        Eb = torch.cat([E0, E0 + d], dim=0)
    else:
        Eb = E0

    o = model(inputs_embeds=Eb, output_hidden_states=True, use_cache=False)
    hs = o.hidden_states
    h_first = hs[1][:, P - 1 : P - 1 + T, :].detach().to(torch.float16).cpu().numpy()
    h_last = hs[-1][:, P - 1 : P - 1 + T, :].detach().to(torch.float16).cpu().numpy()
    if pert_delta is None:
        return h_first[0], h_last[0]
    return h_first, h_last


@torch.no_grad()
def forward_embeds_first_last(
    model: Any,
    prompt_ids: np.ndarray,
    e_ref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single parallel forward pass from saved softloop ``(prompt_ids, e_ref)`` recovering Layer-1 and Layer-L."""
    emb_fn = model.get_input_embeddings()
    p = torch.as_tensor(np.asarray(prompt_ids, dtype=np.int64).ravel(), device="cuda")
    P = int(p.numel())
    e_t = torch.as_tensor(np.asarray(e_ref), device="cuda", dtype=emb_fn.weight.dtype)
    S = int(e_t.shape[0])
    ep = emb_fn(p).detach()  # [P, D]
    seq_e = torch.cat([ep, e_t[:-1]], dim=0).unsqueeze(0)  # [1, P+S-1, D]
    o = model(inputs_embeds=seq_e, output_hidden_states=True, use_cache=False)
    hs = o.hidden_states
    h_first = hs[1][0, P - 1 : P - 1 + S, :].detach().to(torch.float16).cpu().numpy()
    h_last = hs[-1][0, P - 1 : P - 1 + S, :].detach().to(torch.float16).cpu().numpy()
    return h_first, h_last


@torch.no_grad()
def run_softloop_states(
    model: Any,
    prompt_ids_1d: np.ndarray,
    steps: int,
    temperature: float = 1.0,
    mode: str = "loop",
    radii: Tuple[float, ...] = (0.0, 0.05, 0.3),
    seed: int = 69,
    sample_seed: int = 123,
    e_ref_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Step-by-step batched softloop/replay/CRN/ind runner saving both Layer-1 and Layer-L for all rows."""
    B = len(radii)
    K = B - 1
    assert radii[0] == 0.0
    p = torch.as_tensor(np.asarray(prompt_ids_1d, dtype=np.int64).ravel(), device="cuda")
    P = int(p.numel())
    emb_fn = model.get_input_embeddings()
    E_vocab = emb_fn.weight.detach()  # [V, D]
    D = int(E_vocab.shape[1])
    V = int(E_vocab.shape[0])
    ep = emb_fn(p).detach().unsqueeze(0).expand(B, P, D).clone()  # [B, P, D]

    k_sub = min(max(8, K), P * D)
    idx_np, srows_np = sparse_simplex(k_sub, P * D, seed)
    idx_t = torch.as_tensor(idx_np, device="cuda", dtype=torch.long)
    u_np = srows_np[:K]  # [K, k_sub]
    for bi in range(K):
        vec = torch.as_tensor(u_np[bi], device="cuda", dtype=ep.dtype) * float(radii[bi + 1])
        flat_row = ep[bi + 1].reshape(-1)
        flat_row[idx_t] = flat_row[idx_t] + vec

    mamba = _is_mamba(model)
    h_first = np.empty((B, steps, D), dtype=np.float16)
    h_last = np.empty((B, steps, D), dtype=np.float16)
    fed_ids = np.empty((B, steps), dtype=np.int32)
    top1_ids = np.empty((B, steps), dtype=np.int32)
    margins = np.empty((steps,), dtype=np.float32)
    e_ref_out = np.empty((steps, D), dtype=np.float32) if mode in ("loop", "replay") else None

    e_ov = None
    if e_ref_override is not None:
        e_ov = torch.as_tensor(e_ref_override, device="cuda", dtype=E_vocab.dtype)

    gen_rng = torch.Generator(device="cuda").manual_seed(sample_seed)
    cache = None
    cur_in = ep  # [B, P, D]
    invT = 1.0 / max(float(temperature), 1e-9)

    for t in range(steps):
        kw: Dict[str, Any] = {"inputs_embeds": cur_in, "output_hidden_states": True, "use_cache": True}
        if cache is not None:
            kw.update(cache)
            if mamba:
                kw["cache_position"] = torch.tensor([P + t - 1], device="cuda")
        elif mamba:
            kw["cache_position"] = torch.arange(P, device="cuda")

        o = model(**kw)
        cache = _cache_kwargs(o)
        hs = o.hidden_states
        h_first[:, t, :] = hs[1][:, -1, :].detach().to(torch.float16).cpu().numpy()
        h_last[:, t, :] = hs[-1][:, -1, :].detach().to(torch.float16).cpu().numpy()

        logits = o.logits[:, -1, :].float()  # [B, V]
        top2 = torch.topk(logits[0], 2).values
        margins[t] = float((top2[0] - top2[1]).item())
        t1 = torch.argmax(logits, dim=-1)
        top1_ids[:, t] = t1.detach().cpu().numpy().astype(np.int32)

        if mode == "argmax":
            tok = t1
            fed_ids[:, t] = tok.detach().cpu().numpy().astype(np.int32)
            cur_in = emb_fn(tok).unsqueeze(1).detach()
        elif mode in ("crn", "ind"):
            if mode == "crn":
                g = -torch.empty((1, V), device="cuda").exponential_(generator=gen_rng).log()
                g = g.expand(B, V)
            else:
                g = -torch.empty((B, V), device="cuda").exponential_(generator=gen_rng).log()
            tok = torch.argmax(logits * invT + g, dim=-1)
            fed_ids[:, t] = tok.detach().cpu().numpy().astype(np.int32)
            cur_in = emb_fn(tok).unsqueeze(1).detach()
        elif mode == "loop":
            probs = F.softmax(logits * invT, dim=-1).to(E_vocab.dtype)
            e_next = probs @ E_vocab  # [B, D]
            e_ref_out[t] = e_next[0].float().cpu().numpy()
            fed_ids[:, t] = top1_ids[:, t]
            cur_in = e_next.unsqueeze(1).detach()
        elif mode == "replay":
            assert e_ov is not None
            probs = F.softmax(logits * invT, dim=-1).to(E_vocab.dtype)
            e_next_self = probs @ E_vocab
            e_ref_out[t] = e_next_self[0].float().cpu().numpy()
            fed_ids[:, t] = top1_ids[:, t]
            e_step = e_ov[t].unsqueeze(0).expand(B, D)
            cur_in = e_step.unsqueeze(1).detach()
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    out: Dict[str, Any] = {
        "prompt_ids": prompt_ids_1d.astype(np.int64),
        "h_first": h_first,
        "h_last": h_last,
        "fed_ids": fed_ids,
        "top1_ids": top1_ids,
        "margins": margins,
        "radii": np.asarray(radii, dtype=np.float32),
    }
    if e_ref_out is not None:
        out["e_ref"] = e_ref_out.astype(np.float32) if mode == "loop" else e_ref_out.astype(np.float16)
    return out


def _model_from_longloop_dir(name: str) -> Optional[str]:
    m = {
        "ds15": "ds15",
        "qwen25": "qwen25",
        "qwen34": "qwen34",
        "qwen35": "qwen35",
        "phi": "phi",
        "mamba": "mamba130",
        "pythia": "pythia410",
        "randqwen": "randqwen_g1.0",
    }
    return m.get(name)


def cmd_extract_existing(args: argparse.Namespace) -> None:
    mkey = args.model
    cfg = MODELS[mkey]
    res_dir = os.path.join(REPO_ROOT, "results")
    out_root = args.out_root
    model, tok, _ = load_model(cfg["path"], dtype=cfg["dtype"])
    model.eval()
    D = int(model.get_input_embeddings().weight.shape[1])
    L_count = int(getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 0)))
    print(f"[extract_existing] loaded {mkey} D={D} layers={L_count}")

    # 0. Sanity alignment test on first softloop or AR run
    seen_eref_hashes = set()

    # 1. Discrete AR trajectories
    if mkey == "ds15":
        ar_globs = [
            ("ar_long_traj", os.path.join(res_dir, "long_traj", "*.npz")),
            ("ar_long_traj2", os.path.join(res_dir, "long_traj2", "*.npz")),
            ("ar_long_traj3", os.path.join(res_dir, "long_traj3", "*.npz")),
            ("ar_long_traj4", os.path.join(res_dir, "long_traj4", "*.npz")),
            ("ar_long_traj_2k", os.path.join(res_dir, "long_traj_2k", "*.npz")),
            ("ar_long_traj_4k", os.path.join(res_dir, "long_traj_4k", "*.npz")),
            ("ar_long4k", os.path.join(res_dir, "long4k", "*.npz")),
        ]
    elif mkey in ("mamba130", "mamba370", "mamba790", "pythia410", "pythia410_step0", "randqwen_g0.35", "randqwen_g1.0", "randqwen_g4.0"):
        ar_globs = [(f"ctrl_ar_{mkey}", os.path.join(res_dir, "ctrl", mkey, "traj", "*.npz"))]
    else:
        ar_globs = []

    for subcat, pat in ar_globs:
        for f in sorted(glob.glob(pat)):
            tag = os.path.splitext(os.path.basename(f))[0]
            out_p = os.path.join(out_root, "ar_existing", mkey, subcat, f"{tag}.npz")
            if os.path.exists(out_p) and not args.overwrite:
                continue
            d = np.load(f, allow_pickle=True)
            pids = np.asarray(d["prompt_ids"], dtype=np.int64).ravel()
            gids = np.asarray(d["gen_ids"], dtype=np.int64).ravel()
            # Keep memory safe on T4 if T > 2500 on 15GB VRAM by using max_len=3000 or 2000 for 4k
            if gids.size > args.max_ar_len:
                gids = gids[: args.max_ar_len]
            t0 = time.time()
            h1, hL = forward_tokens_first_last(model, pids, gids)
            _save_npz(
                out_p,
                {"h_first": h1, "h_last": hL, "prompt_ids": pids, "gen_ids": gids},
                {"model": mkey, "mode": "ar_greedy", "source": os.path.relpath(f, res_dir), "N": int(gids.size), "layer_first": 1, "layer_last": L_count},
            )
            print(f"  [AR] {mkey}/{subcat}/{tag} N={gids.size} ({time.time()-t0:.2f}s)")

    # 1b. DeepSeek results_pecs prompts (layer 1 & layer last from result.json + saved .pt tensors)
    if mkey == "ds15" and os.path.exists("/u0/grego/LLM/results_pecs"):
        for pdir in sorted(glob.glob("/u0/grego/LLM/results_pecs/*")):
            if not os.path.isdir(pdir) or os.path.basename(pdir) == "trash":
                continue
            rfile = os.path.join(pdir, "result.json")
            if not os.path.exists(rfile):
                continue
            tag = os.path.basename(pdir)
            out_p = os.path.join(out_root, "pecs_ds15", f"{tag}.npz")
            if os.path.exists(out_p) and not args.overwrite:
                continue
            try:
                rdata = json.load(open(rfile))
                prompt_text = rdata.get("prompt", "")
                gen_text = rdata.get("generated_text", "")
                if not prompt_text or not gen_text:
                    continue
                p_ids = np.asarray(tok(prompt_text, add_special_tokens=True)["input_ids"], dtype=np.int64)
                full_ids = np.asarray(tok(prompt_text + gen_text, add_special_tokens=True)["input_ids"], dtype=np.int64)
                g_ids = full_ids[p_ids.size:] if full_ids.size > p_ids.size + 10 else np.asarray(tok(gen_text, add_special_tokens=False)["input_ids"], dtype=np.int64)
                if g_ids.size < 20:
                    continue
                gids = g_ids[: args.max_ar_len]
                t0 = time.time()
                h1, hL = forward_tokens_first_last(model, p_ids, gids)
                payload = {"h_first": h1, "h_last": hL, "prompt_ids": p_ids, "gen_ids": gids}
                # Also extract exact historical layer-0 tensor from hidden_states_first.pt if present
                h0_pt = os.path.join(pdir, "hidden_states_first.pt")
                if os.path.exists(h0_pt):
                    t0_arr = torch.load(h0_pt, map_location="cpu", weights_only=False)
                    if torch.is_tensor(t0_arr):
                        if t0_arr.ndim == 3:
                            t0_arr = t0_arr[0]
                        payload["h_layer0"] = t0_arr[: gids.size].to(torch.float16).numpy()
                _save_npz(
                    out_p,
                    payload,
                    {"model": "ds15", "mode": "ar_pecs", "prompt": tag, "N": int(gids.size), "layer_first": 1, "layer_last": L_count},
                )
                print(f"  [PECS] {tag} N={gids.size} ({time.time()-t0:.2f}s)")
            except Exception as exc:
                print(f"  [PECS SKIP] {tag}: {exc}")

    # 2. Teacher-Forced (results/longtf/<longtf_key>/a1.npz) unperturbed + perturbed
    ltf = cfg["longtf"]
    if ltf:
        a1_path = os.path.join(res_dir, "longtf", ltf, "a1.npz")
        if os.path.exists(a1_path):
            out_p = os.path.join(out_root, "tf_existing", f"{mkey}_longtf.npz")
            if not os.path.exists(out_p) or args.overwrite:
                d = np.load(a1_path, allow_pickle=True)
                pids = np.asarray(d["prompt_ids"], dtype=np.int64).ravel()
                gids = np.asarray(d["gen_ids"], dtype=np.int64).ravel()
                simplex = np.asarray(d["simplex"], dtype=np.float32)
                subspace = np.asarray(d["subspace"], dtype=np.int64)
                r0 = float(d["radii"][0]) if "radii" in d else 0.01
                P, T = pids.size, gids.size
                # Build two TF perturbations: [exact saved r0, strong r=0.5]
                deltas = np.zeros((2, P + T - 1, D), dtype=np.float32)
                for row_i, mag in enumerate([r0, max(0.3, r0)]):
                    flat_p = np.zeros((P * D,), dtype=np.float32)
                    u = simplex[0] * mag
                    valid_sub = subspace[subspace < P * D]
                    flat_p[valid_sub] = u[: valid_sub.size]
                    deltas[row_i, :P, :] = flat_p.reshape(P, D)
                t0 = time.time()
                h1_all, hL_all = forward_tokens_first_last(model, pids, gids, pert_delta=deltas)
                _save_npz(
                    out_p,
                    {"h_first": h1_all, "h_last": hL_all, "prompt_ids": pids, "gen_ids": gids, "radii": np.array([0.0, r0, max(0.3, r0)], dtype=np.float32)},
                    {"model": mkey, "mode": "teacher_forced", "source": os.path.relpath(a1_path, res_dir), "N": int(T), "layer_first": 1, "layer_last": L_count},
                )
                print(f"  [TF] {mkey} N={T} ({time.time()-t0:.2f}s)")

    # 3. Unperturbed softloop / CRN / Ind from longloop, longloop_prompt, longloop_v3b, softloop_sample
    ll_name = cfg["longloop"]
    if ll_name:
        ll_globs = [
            ("longloop", os.path.join(res_dir, "longloop", ll_name, "*", "*", "softloop.npz")),
            ("longloop_prompt", os.path.join(res_dir, "longloop_prompt", ll_name, "*", "*", "*", "softloop.npz")),
            ("longloop_v3b", os.path.join(res_dir, "longloop_v3b", ll_name, "*", "*", "*", "softloop.npz")),
            ("longloop_v3b_long", os.path.join(res_dir, "longloop_v3b", ll_name, "long3000", "*", "softloop.npz")),
            ("longloop_v3b_prompt", os.path.join(res_dir, "longloop_v3b_prompt", ll_name, "*", "*", "*", "softloop.npz")),
            ("softloop_sample", os.path.join(res_dir, "softloop_sample", ll_name if ll_name != "qwen34" else "qwen3_4b", "**", "softloop.npz")),
        ]
        # Also scan softloop/, softloop_val/, softloop_dense*, softloop_long/ where present
        soft_map = {
            "ds15": ["ds15"],
            "qwen25": ["qwen25_3b"],
            "qwen34": ["qwen3_4b"],
            "qwen35": ["qwen3_5"],
            "phi": ["phi4mini"],
            "mamba130": ["mamba130"],
            "pythia410": ["pythia410"],
            "randqwen_g1.0": ["randqwen"],
        }
        for sdir_name in soft_map.get(mkey, []):
            for base_sub in ("softloop", "softloop_val", "softloop_dense", "softloop_dense10"):
                ll_globs.append((base_sub, os.path.join(res_dir, base_sub, sdir_name, "**", "softloop.npz")))
        if mkey == "ds15":
            ll_globs.append(("softloop_long", os.path.join(res_dir, "softloop_long", "*", "softloop.npz")))
            ll_globs.append(("softloop_rscale", os.path.join(res_dir, "softloop_rscale", "**", "softloop.npz")))

        for subcat, pat in ll_globs:
            for f in sorted(glob.glob(pat, recursive=True)):
                rel = os.path.relpath(f, res_dir).replace("\\", "/").replace("/softloop.npz", "")
                tag = rel.replace("/", "__")
                out_p = os.path.join(out_root, "softloop_existing", mkey, f"{tag}.npz")
                if os.path.exists(out_p) and not args.overwrite:
                    continue
                try:
                    d = np.load(f, allow_pickle=True)
                except Exception as exc:
                    print(f"  [SKIP BAD] {f}: {exc}")
                    continue
                if "e_ref" not in d or "prompt_ids" not in d:
                    continue
                pids = np.asarray(d["prompt_ids"], dtype=np.int64).ravel()
                e_ref = np.asarray(d["e_ref"], dtype=np.float32)
                if e_ref.shape[0] > args.max_softloop_len:
                    e_ref = e_ref[: args.max_softloop_len]
                # Deduplicate replay when identical to paired loop r=0 reference
                sig = hashlib.blake2b(np.ascontiguousarray(pids).tobytes() + np.ascontiguousarray(e_ref[:64]).tobytes(), digest_size=12).hexdigest()
                if sig in seen_eref_hashes and "/replay" in f.replace("\\", "/"):
                    continue
                seen_eref_hashes.add(sig)
                meta_file = os.path.join(os.path.dirname(f), "meta.json")
                mdata = json.load(open(meta_file)) if os.path.exists(meta_file) else {}
                t0 = time.time()
                h1, hL = forward_embeds_first_last(model, pids, e_ref)
                payload = {
                    "h_first": h1,
                    "h_last": hL,
                    "prompt_ids": pids,
                }
                for key in ("greedy_ids", "m_ref", "ent_ref", "sig_read"):
                    if key in d:
                        payload[key] = np.asarray(d[key])[: e_ref.shape[0]]
                _save_npz(
                    out_p,
                    payload,
                    {
                        "model": mkey,
                        "subcat": subcat,
                        "source": rel,
                        "mode": mdata.get("mode", "softloop"),
                        "T": mdata.get("T", None),
                        "N": int(e_ref.shape[0]),
                        "layer_first": 1,
                        "layer_last": L_count,
                    },
                )
                print(f"  [SOFT-EX] {mkey}/{tag} N={e_ref.shape[0]} ({time.time()-t0:.2f}s)")


def cmd_run_paired(args: argparse.Namespace) -> None:
    mkey = args.model
    cfg = MODELS[mkey]
    out_root = args.out_root
    model, tok, _ = load_model(cfg["path"], dtype=cfg["dtype"])
    model.eval()
    D = int(model.get_input_embeddings().weight.shape[1])
    L_count = int(getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 0)))
    print(f"[run_paired] loaded {mkey} D={D} layers={L_count}")

    # Determine prompt set per model tier (fast paired sweep for phi/qwen35 so full suite finishes promptly)
    fast_pair = mkey in ("phi", "qwen35")
    if fast_pair:
        prompt_names_loop = ["history_of_computing", "cybersecurity"]
        temps = [0.5, 1.0]
    elif mkey in ("ds15", "qwen34", "qwen25", "mamba130", "pythia410", "randqwen_g1.0"):
        prompt_names_loop = ["history_of_computing", "interstellar", "cybersecurity"] if mkey in ("ds15", "qwen34", "mamba130") else ["history_of_computing", "cybersecurity"]
        temps = [0.2, 0.5, 1.0, 2.0] if mkey in ("ds15", "qwen34", "mamba130", "pythia410", "randqwen_g1.0") else [0.5, 1.0, 2.0]
    else:
        prompt_names_loop = ["history_of_computing"]
        temps = [1.0]

    # 1. Paired Closed-Loop vs Replay (row 0 = ref, row 1 = sparse r=0.05, row 2 = sparse r=0.3)
    steps_loop = min(args.paired_steps, 500) if fast_pair else args.paired_steps
    for pname in prompt_names_loop:
        pids = np.asarray(tok(PROMPTS_FALLBACK[pname], return_tensors="np")["input_ids"], dtype=np.int64).ravel()
        for T in temps:
            if fast_pair and pname != "history_of_computing" and T != 1.0:
                continue
            # Keep multi-prompt loop across main T=1.0, and p1 across all T
            if not fast_pair and pname != "history_of_computing" and T not in (0.5, 1.0):
                continue
            out_loop = os.path.join(out_root, "paired_loop_replay", mkey, f"{pname}__T{T}__loop.npz")
            out_repl = os.path.join(out_root, "paired_loop_replay", mkey, f"{pname}__T{T}__replay.npz")
            if os.path.exists(out_loop) and os.path.exists(out_repl) and not args.overwrite:
                continue
            t0 = time.time()
            res_l = run_softloop_states(model, pids, steps=steps_loop, temperature=T, mode="loop", radii=(0.0, 0.05, 0.3), seed=69)
            res_r = run_softloop_states(model, pids, steps=steps_loop, temperature=T, mode="replay", radii=(0.0, 0.05, 0.3), seed=69, e_ref_override=res_l["e_ref"].astype(np.float32))
            flips_l = [int(np.sum(res_l["fed_ids"][k] != res_l["fed_ids"][0])) for k in (1, 2)]
            flips_r = [int(np.sum(res_r["fed_ids"][k] != res_r["fed_ids"][0])) for k in (1, 2)]
            _save_npz(out_loop, {**res_l, "e_ref": res_l["e_ref"].astype(np.float16)}, {"model": mkey, "mode": "soft_loop", "prompt": pname, "T": T, "N": steps_loop, "flips": flips_l, "layer_first": 1, "layer_last": L_count})
            _save_npz(out_repl, res_r, {"model": mkey, "mode": "replay", "prompt": pname, "T": T, "N": steps_loop, "flips": flips_r, "layer_first": 1, "layer_last": L_count})
            print(f"  [LOOP vs REPLAY] {mkey} {pname} T={T} flips_L={flips_l} flips_R={flips_r} ({time.time()-t0:.1f}s)")

    # 2. Paired Free-Run AR Unperturbed vs Perturbed (r=0, r=0.02, r=0.25)
    ar_prompts = ["interstellar", "cybersecurity", "childhood", "future_of_work", "great_emu_war", "history_of_computing", "evolution_of_language", "climate_models"]
    for idx_p, pname in enumerate(ar_prompts):
        if idx_p < 3 or (not fast_pair and mkey in ("qwen25", "qwen34")):
            radii = (0.0, 0.02, 0.25) if idx_p < 3 else (0.0, 0.2)
            out_ar = os.path.join(out_root, "paired_ar", mkey, f"{pname}.npz")
            if os.path.exists(out_ar) and not args.overwrite:
                continue
            pids = np.asarray(tok(PROMPTS_FALLBACK[pname], return_tensors="np")["input_ids"], dtype=np.int64).ravel()
            t0 = time.time()
            n_ar = 600 if fast_pair else 900
            res_ar = run_softloop_states(model, pids, steps=n_ar, temperature=1.0, mode="argmax", radii=radii, seed=69)
            flips = [int(np.sum(res_ar["fed_ids"][k] != res_ar["fed_ids"][0])) for k in range(1, len(radii))]
            _save_npz(out_ar, res_ar, {"model": mkey, "mode": "free_run_ar", "prompt": pname, "N": n_ar, "flips": flips, "layer_first": 1, "layer_last": L_count})
            print(f"  [AR PAIRED] {mkey} {pname} flips={flips} ({time.time()-t0:.1f}s)")

    # 3. Paired CRN vs Independent Sampling (T=1.0)
    if mkey in ("ds15", "qwen34", "phi", "qwen35", "qwen25", "mamba130", "pythia410", "randqwen_g1.0"):
        crn_ps = ["history_of_computing"] if fast_pair else ["history_of_computing", "interstellar"][: (2 if mkey in ("ds15", "qwen34", "mamba130") else 1)]
        for pname in crn_ps:
            pids = np.asarray(tok(PROMPTS_FALLBACK[pname], return_tensors="np")["input_ids"], dtype=np.int64).ravel()
            for smode in ("crn", "ind"):
                out_s = os.path.join(out_root, "paired_sampling", mkey, f"{pname}__{smode}.npz")
                if os.path.exists(out_s) and not args.overwrite:
                    continue
                t0 = time.time()
                res_s = run_softloop_states(model, pids, steps=steps_loop, temperature=1.0, mode=smode, radii=(0.0, 0.05, 0.3), seed=69, sample_seed=123)
                flips = [int(np.sum(res_s["fed_ids"][k] != res_s["fed_ids"][0])) for k in (1, 2)]
                _save_npz(out_s, res_s, {"model": mkey, "mode": smode, "prompt": pname, "T": 1.0, "N": steps_loop, "flips": flips, "layer_first": 1, "layer_last": L_count})
                print(f"  [{smode.upper()}] {mkey} {pname} flips={flips} ({time.time()-t0:.1f}s)")


def cmd_verify_align(args: argparse.Namespace) -> None:
    """Verify exact numerical agreement between step-by-step decoding and parallel forward."""
    mkey = args.model
    cfg = MODELS[mkey]
    model, tok, _ = load_model(cfg["path"], dtype=cfg["dtype"])
    model.eval()
    pids = np.asarray(tok(PROMPTS_FALLBACK["history_of_computing"], return_tensors="np")["input_ids"], dtype=np.int64).ravel()

    # Step-by-step 64 steps loop
    res_step = run_softloop_states(model, pids, steps=64, temperature=1.0, mode="loop", radii=(0.0,), seed=69)
    h1_par, hL_par = forward_embeds_first_last(model, pids, res_step["e_ref"].astype(np.float32))
    d1 = float(np.max(np.abs(h1_par.astype(np.float32) - res_step["h_first"][0].astype(np.float32))))
    dL = float(np.max(np.abs(hL_par.astype(np.float32) - res_step["h_last"][0].astype(np.float32))))

    res_ar = run_softloop_states(model, pids, steps=64, temperature=1.0, mode="argmax", radii=(0.0,), seed=69)
    ar1, arL = forward_tokens_first_last(model, pids, res_ar["fed_ids"][0])
    a1 = float(np.max(np.abs(ar1.astype(np.float32) - res_ar["h_first"][0].astype(np.float32))))
    aL = float(np.max(np.abs(arL.astype(np.float32) - res_ar["h_last"][0].astype(np.float32))))
    print(f"[verify_align {mkey}] softloop max_abs: L1={d1:.6f} LL={dL:.6f} | argmax max_abs: L1={a1:.6f} LL={aL:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify_align", "extract_existing", "run_paired"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS.keys()))
    ap.add_argument("--out-root", default="/u0/grego/LLM/rp_extracted")
    ap.add_argument("--paired-steps", type=int, default=700)
    ap.add_argument("--max-ar-len", type=int, default=2000)
    ap.add_argument("--max-softloop-len", type=int, default=2000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.cmd == "verify_align":
        cmd_verify_align(args)
    elif args.cmd == "extract_existing":
        cmd_extract_existing(args)
    elif args.cmd == "run_paired":
        cmd_run_paired(args)


if __name__ == "__main__":
    main()
