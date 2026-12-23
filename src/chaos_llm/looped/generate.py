"""Token-axis four-mode protocol for looped language models.

Modes (--mode):
  ar      greedy autoregressive feedback (each row feeds its own argmax token)
  loop    closed loop: softmax expected embedding feedback at temperature T
  replay  matched replay: every row feeds the reference row's recorded e_ref
  crn     common-random-numbers token sampling: one token sampled from the
          reference distribution is fed to every row
  tf      teacher forcing: every row feeds the reference greedy token stream
          (requires --ref-file pointing to an ar run's softloop.npz)

Rows per run: 1 unperturbed reference (r=0) + K perturbed directions of norm r
on the flattened prompt input-embedding matrix (repo convention).

Records the same core quantities as src/chaos_llm/run_softloop.py plus
within-token loop-axis hidden states (per pass and per layer in every pass).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# allow running from repo root without install
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO not in sys.path and os.path.isdir(os.path.join(_REPO, "src")):
    sys.path.insert(0, os.path.join(_REPO, "src"))

from chaos_llm.looped.adapters import (BaseAdapter, OuroAdapter, HuginnAdapter,  # noqa: E402
                                       SenseNovaAdapter, InklingAdapter, detect_family, _pick_layers)
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig  # noqa: E402


def _restore_inkling_fp32_modules(model):
    """Match from_pretrained's fp32-module policy for from_config random models.

    Inkling's router explicitly computes in float32. A blanket model.to(bfloat16)
    otherwise casts its weight and makes random initialization fail at prefill.
    """
    keep = set(getattr(model, "_keep_in_fp32_modules_strict", []) or [])
    keep |= set(getattr(model, "_keep_in_fp32_modules", []) or [])
    if not keep:
        return
    for name, module in model.named_modules():
        dotted = "." + name + "."
        if any(name == k or name.endswith("." + k) or ("." + k + ".") in dotted for k in keep):
            module.float()
    # Some keep-in-fp32 entries name a parameter or buffer rather than a
    # module (for example `mlp.gate.weight`). Cast those explicitly.
    for name, param in model.named_parameters():
        if any(name == k or name.endswith("." + k) for k in keep):
            param.data = param.data.float()
    for name, buffer in model.named_buffers():
        if any(name == k or name.endswith("." + k) for k in keep):
            buffer.data = buffer.data.float()


def load_adapter(model_path, family="auto", dtype="bfloat16", R=None, random_init=False,
                 attn="sdpa"):
    path = os.path.expanduser(model_path)
    if family in (None, "", "auto"):
        family = detect_family(path)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    td = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if family == "inkling":
        from transformers import Inkling2LoopForConditionalGeneration
        if random_init:
            cfg = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
            model = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=td)
            model = model.to(device="cuda").eval()
            _restore_inkling_fp32_modules(model)
        else:
            kw = dict(local_files_only=True, low_cpu_mem_usage=True)
            try:
                model = Inkling2LoopForConditionalGeneration.from_pretrained(
                    path, dtype=td, device_map="cuda", **kw)
            except TypeError:
                model = Inkling2LoopForConditionalGeneration.from_pretrained(
                    path, torch_dtype=td, device_map="cuda", **kw)
            model = model.eval()
    elif family == "ouro":
        # Ouro checkpoints omit pad_token_id from config.json; newer transformers
        # raises on the missing attribute inside OuroModel.__init__.
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        if not hasattr(cfg, "pad_token_id"):
            cfg.pad_token_id = None
        if random_init:
            try:
                model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=td)
            except TypeError:
                model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=td)
            model = model.to("cuda").eval()
        else:
            kw = dict(config=cfg, trust_remote_code=True, local_files_only=True,
                      low_cpu_mem_usage=True, device_map="cuda")
            try:
                model = AutoModelForCausalLM.from_pretrained(path, dtype=td, **kw)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=td, **kw)
            model = model.eval()
    elif random_init:
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        try:
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=td)
        except TypeError:
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=td)
        model = model.to("cuda").eval()
    else:
        kw = dict(trust_remote_code=True, local_files_only=True, low_cpu_mem_usage=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=td, device_map="cuda", **kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=td, device_map="cuda", **kw)
        model = model.eval()
    if family == "ouro":
        ad = OuroAdapter(model, tok, path)
    elif family == "huginn":
        ad = HuginnAdapter(model, tok, path)
    elif family == "sensenova":
        ad = SenseNovaAdapter(model, tok, path)
    elif family == "inkling":
        ad = InklingAdapter(model, tok, path)
    else:
        raise NotImplementedError(f"family {family} not yet supported in adapter")
    if R is not None:
        ad.set_R(R)
    ad.random_init = random_init
    return ad, family


def read_prompt(spec, index=0):
    if spec.startswith("@"):
        lines = open(spec[1:], encoding="utf-8").read().splitlines()
        line = lines[int(index)]
        return line.split("\t", 1)[1] if "\t" in line else line
    return spec


def make_directions(K, P, D, r, seed, mode="dense"):
    rng = np.random.default_rng(seed + 20250000)
    if mode == "dense":
        U = rng.standard_normal((K, P * D), dtype=np.float32)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        U *= r
        return U.reshape(K, P, D), None, None
    elif mode == "simplex":
        total = P * D
        idx = rng.choice(total, size=K, replace=False)
        eye = np.eye(K, dtype=np.float32)
        v = eye - np.ones((K, K), dtype=np.float32) / K
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v *= r
        return None, idx, v
    raise ValueError(mode)


def exit_pdf_from_gates(gates_list):
    """Ouro-style cumulative hazard: p_k = sigmoid(g_k) prod_{j<k}(1-sigmoid(g_j))."""
    g = torch.stack([x.reshape(x.shape[0], -1)[:, 0] for x in gates_list], dim=1).float()
    lam = torch.sigmoid(g)
    B, R = lam.shape
    pdf = torch.zeros(B, R, device=lam.device)
    rem = torch.ones(B, device=lam.device)
    for k in range(R):
        if k < R - 1:
            pdf[:, k] = lam[:, k] * rem
            rem = rem * (1.0 - lam[:, k])
        else:
            pdf[:, k] = rem
    return pdf


def remove_component_hooks(ad):
    for h in getattr(ad, "_component_hooks", []):
        h.remove()
    ad._component_hooks = []


def install_component_hooks(ad, family, component, layers, scale):
    """Scale a residual branch after prefill, leaving the prompt state untouched."""
    remove_component_hooks(ad)
    if not component or scale == 1.0:
        return
    if family == "ouro":
        modules = ad.model.model.layers
    elif family == "inkling":
        modules = ad.text.layers
    else:
        raise ValueError(f"component interventions not implemented for {family}")
    ad._component_hooks = []
    attr = 'self_attn' if component == 'attention' else component
    for layer in layers:
        if not hasattr(modules[layer], attr):
            raise ValueError(f"{family} layer {layer} has no {component}")
        def hook(mod, inp, out, scale=scale):
            if isinstance(out, tuple):
                return (out[0] * scale,) + out[1:]
            return out * scale
        ad._component_hooks.append(getattr(modules[layer], attr).register_forward_hook(hook))


@torch.inference_mode()
def run_job(ad, family, args):
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    device = "cuda"
    if args.R is not None:
        ad.set_R(args.R)
    R = ad.get_R()
    rep = ad.R if hasattr(ad, "R") else R
    D = ad.hidden_size
    n_layers = ad.n_layers
    if args.save_layers:
        layers = [int(x) for x in args.save_layers.split(",")]
    else:
        layers = _pick_layers(n_layers, args.n_probe)
    nl = len(layers)
    last_layer = n_layers - 1
    probe_set = sorted(set(layers + [last_layer]))
    # hook keys for adapters that use (block, idx). Ouro hooks take plain layer ids.
    if family == "ouro":
        capture = {"layers": probe_set}
    elif family == "huginn":
        n_pre, n_core = ad.n_pre, ad.n_core
        keymap = {}
        l2key = {}
        for l in probe_set:
            if l < n_pre:
                key = ("prelude", l)
            elif l < n_pre + n_core:
                key = ("core_block", l - n_pre)
            else:
                key = ("coda", l - n_pre - n_core)
            keymap[key] = l
            l2key[l] = key
        capture = {"core_last": True, "layers_map": keymap}
    elif family in ("huginn", "sensenova", "inkling"):
        keymap = {("layer", int(l)): int(l) for l in probe_set}
        l2key = {int(l): ("layer", int(l)) for l in probe_set}
        if family == "inkling":
            # loop-end layer is always hooked to define within-token pass boundaries
            pe = int(ad.loop_end - 1)
            if pe not in probe_set:
                probe_set = sorted(set(probe_set + [pe]))
                keymap[("layer", pe)] = pe
                l2key[pe] = ("layer", pe)
        capture = {"layers_map": keymap}
    else:
        capture = {}

    text = read_prompt(args.prompt, args.prompt_index)
    pids = ad.tok(text, return_tensors="pt").input_ids.to(device)
    P = int(pids.shape[1])
    K = int(args.dirs)
    B = 1 + K
    steps = int(args.steps)

    # Prompt embeddings & perturbation
    E0 = ad.embed_ids(pids)[0].float()  # [P, D] float32
    Eb = E0[None].expand(B, -1, -1).clone()
    U, idx, srows = make_directions(K, P, D, args.r, args.seed, args.direction_mode)
    if U is not None:
        Eb[1:] += torch.as_tensor(U, device=device, dtype=torch.float32)
    else:
        flat = Eb[1:].reshape(K, -1)
        idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
        sr_t = torch.as_tensor(srows, device=device, dtype=torch.float32)
        for k in range(K):
            flat[k, idx_t] += sr_t[k]
    Eb = Eb.to(ad.embed_dtype)
    # Effective radius after casting to the model embedding dtype. This matters
    # for ultrafine perturbations that sit near float32/bfloat16 resolution.
    E0d = E0.to(ad.embed_dtype)
    r_eff = torch.linalg.vector_norm((Eb[1:] - E0d[None]).float(), dim=(1, 2)).cpu().numpy()

    # external reference streams
    ref_ids = None
    e_file = None
    if args.mode == "tf":
        assert args.ref_file, "--mode tf requires --ref-file (AR run npz)"
        d = np.load(args.ref_file, allow_pickle=True)
        ref_ids = np.asarray(d["top1_ref"], dtype=np.int64) if "top1_ref" in d.files else np.asarray(d["fed_ids"][0], dtype=np.int64)
        assert len(ref_ids) >= steps, f"ref ids len {len(ref_ids)} < steps {steps}"
    if args.mode == "replay":
        assert args.ref_file, "--mode replay requires --ref-file (loop run npz)"
        d = np.load(args.ref_file, allow_pickle=True)
        e_file = np.asarray(d["e_ref"], dtype=np.float32)
        assert e_file.shape[0] >= steps

    # init states for Huginn (common across rows; per-call fixed stream)
    init_prompt = None
    huginn_gen = None
    if family == "huginn":
        if args.init_scale > 0:
            g = torch.Generator(device=device).manual_seed(12345)
            std = 0.0
            try:
                std = float(ad.model.config.init_values["std"])
            except Exception:
                std = 0.02
            if std <= 0:
                std = 0.02
            init_prompt = torch.randn((1, P, D), generator=g, device=device, dtype=ad.embed_dtype) * (std * args.init_scale)
            init_prompt = init_prompt.expand(B, -1, -1).contiguous()
            huginn_gen = torch.Generator(device=device).manual_seed(54321)
        else:
            init_prompt = torch.zeros((B, P, D), device=device, dtype=ad.embed_dtype)

    # ---- prefill or exact trajectory continuation ----
    mask = torch.ones((B, P), dtype=torch.long, device=device)
    offset = 0
    resume_meta = None
    if args.resume_from:
        try:
            resume_meta = torch.load(args.resume_from, map_location=device, weights_only=False)
        except TypeError:
            resume_meta = torch.load(args.resume_from, map_location=device)
        checks = {
            "R": R, "r": float(args.r), "mode": args.mode,
            "temp": float(args.temp), "loop_alpha": float(args.loop_alpha),
            "seed": int(args.seed), "prompt_index": int(args.prompt_index),
            "sample_independent": bool(args.sample_independent), "sample_seed": int(args.sample_seed),
        }
        if not args.resume_allow_temp_change:
            checks["temp"] = float(args.temp)
        for key, value in checks.items():
            if key in resume_meta and resume_meta[key] != value:
                raise ValueError(f"resume mismatch for {key}: {resume_meta[key]} != {value}")
        if not np.array_equal(np.asarray(resume_meta["prompt_ids"]), pids[0].cpu().numpy()):
            raise ValueError("resume prompt_ids do not match the current prompt")
        offset = int(resume_meta["offset"])
        cache = resume_meta["cache"]
        logits = resume_meta["logits"]
        print(f"[resume] offset={offset} cache={args.resume_from}", flush=True)
    else:
        if family == "huginn":
            out = ad.prefill(Eb, attention_mask=mask, init_states=init_prompt)
        else:
            out = ad.prefill(Eb, attention_mask=mask)
        cache = out["cache"]
        readout = out["readout"][:, -1, :]
        logits = ad.logits_from_readout(readout)

    # Interventions begin only after prefill: prompt representations and the
    # initial perturbation are identical across component conditions.
    install_component_hooks(ad, family, args.component,
                            [int(x) for x in args.component_layers.split(",") if x.strip()],
                            args.component_scale)

    # arrays
    dh_lp = np.zeros((K, nl, R, steps), np.float32) if not args.no_lp else None
    hn_lp = np.zeros((nl, R, steps), np.float32) if not args.no_lp else None
    dh_read = np.zeros((K, steps), np.float32)
    hn_read = np.zeros(steps, np.float32)
    dh_pass = np.zeros((K, R, steps), np.float32)
    hn_pass = np.zeros((R, steps), np.float32)
    m_ref = np.zeros(steps, np.float32) if not args.minimal else np.zeros((0,), np.float32)
    ent_ref = np.zeros(steps, np.float32) if not args.minimal else np.zeros((0,), np.float32)
    top1_ref = np.zeros(steps, np.int64)
    top2_ref = np.zeros(steps, np.int64) if not args.minimal else np.zeros((0,), np.int64)
    top1_rows = np.zeros((B, steps), np.int64)
    m_rows = np.zeros((B, steps), np.float32) if not args.minimal else np.zeros((0,), np.float32)
    ent_rows = np.zeros((B, steps), np.float32) if not args.minimal else np.zeros((0,), np.float32)
    flips = np.zeros((K, steps), np.int8)
    e_ref = np.zeros((steps, D), np.float32) if not args.minimal else np.zeros((0,), np.float32)
    fed_ids = np.zeros((B, steps), np.int64) - 1 if not args.minimal else np.zeros((0,), np.int64)
    sampled_rows = np.zeros((B, steps), np.int64) - 1 if args.mode == "crn" else np.zeros((0,), np.int64)
    exit_pdf_rows = np.zeros((B, R, steps), np.float32) if not args.minimal else np.zeros((0,), np.float32)
    exit_exp_rows = np.zeros((B, steps), np.float32) if not args.minimal else np.zeros((0,), np.float32)
    if args.save_states:
        h_ref_read = np.zeros((steps, D), np.float16)
        if not args.save_readout_only:
            h_ref_pass = np.zeros((R, steps, D), np.float16)
            h_ref_layers = np.zeros((nl, steps, D), np.float16)
        h_rows_read = np.zeros((B, steps, D), np.float16) if args.save_all_rows else None

    sgen = None
    if args.mode == "crn":
        sgen = torch.Generator(device=device).manual_seed(args.sample_seed)

    t_start = time.time()
    for t in range(steps):
        # ---------- stats from logits ----------
        am = torch.argmax(logits, dim=-1)
        top1_ref[t] = int(am[0].item())
        top1_rows[:, t] = am.cpu().numpy()
        if not args.minimal:
            logp = torch.log_softmax(logits, dim=-1)
            m_rows_t = torch.topk(logits, 2, dim=-1)
            margin = m_rows_t.values[:, 0] - m_rows_t.values[:, 1]
            ent = -(logp.exp() * logp).sum(-1)
            top2 = torch.topk(logits[0], 2)
            top2_ref[t] = int(top2.indices[1].item() if int(top2.indices[0].item()) == top1_ref[t]
                              else top2.indices[0].item())
            m_ref[t] = float(margin[0].item())
            ent_ref[t] = float(ent[0].item())
            m_rows[:, t] = margin.cpu().numpy()
            ent_rows[:, t] = ent.cpu().numpy()
        flips[:, t] = (top1_rows[1:, t] != top1_rows[0, t]).astype(np.int8)

        # ---------- decide next input embedding ----------
        if args.mode == "ar":
            ids = am
            e_next = ad.embed_ids(ids[:, None])  # [B,1,D]
            if not args.minimal:
                fed_ids[:, t] = ids.cpu().numpy()
                e_ref[t] = e_next[0, 0].float().cpu().numpy()
        elif args.mode == "tf":
            ids = torch.full((B,), int(ref_ids[t]), dtype=torch.long, device=device)
            e_next = ad.embed_ids(ids[:, None])
            if not args.minimal:
                fed_ids[:, t] = ids.cpu().numpy()
                e_ref[t] = e_next[0, 0].float().cpu().numpy()
        elif args.mode == "replay":
            en = torch.as_tensor(e_file[t], device=device, dtype=ad.embed_dtype)
            e_next = en[None, None, :].expand(B, 1, -1).contiguous()
            if not args.minimal:
                e_ref[t] = e_file[t]
        elif args.mode == "loop":
            pt = torch.softmax(logits / args.temp, dim=-1)
            e_soft = ad.expected_embedding(pt)
            if args.loop_alpha < 1.0:
                e_hard = ad.embed_ids(am[:, None])[:, 0, :]
                e_next = (args.loop_alpha * e_soft + (1.0 - args.loop_alpha) * e_hard)[:, None, :]
            else:
                e_next = e_soft[:, None, :]
            if not args.minimal:
                e_ref[t] = e_next[0, 0].float().cpu().numpy()
        elif args.mode == "crn":
            if args.sample_independent:
                p_rows = torch.softmax(logits / args.temp, dim=-1)
                ids = torch.multinomial(p_rows, 1, generator=sgen)[:, 0]
            else:
                p_ref = torch.softmax(logits[0] / args.temp, dim=-1)
                tok = int(torch.multinomial(p_ref, 1, generator=sgen).item())
                ids = torch.full((B,), tok, dtype=torch.long, device=device)
            sampled_rows[:, t] = ids.cpu().numpy()
            e_next = ad.embed_ids(ids[:, None])
            if not args.minimal:
                fed_ids[:, t] = ids.cpu().numpy()
                e_ref[t] = e_next[0, 0].float().cpu().numpy()

        # ---------- forward one token at absolute position P + offset + t ----------
        pos = P + offset + t
        if family == "huginn":
            if args.init_scale > 0:
                s0 = torch.randn((1, 1, D), generator=huginn_gen, device=device, dtype=ad.embed_dtype)
                try:
                    std = float(ad.model.config.init_values["std"])
                except Exception:
                    std = 0.02
                if std <= 0:
                    std = 0.02
                s0 = (s0 * (std * args.init_scale)).expand(B, -1, -1).contiguous()
            else:
                s0 = torch.zeros((B, 1, D), device=device, dtype=ad.embed_dtype)
            out = ad.step(e_next, cache, pos, capture=capture if capture else None, init_states=s0)
        else:
            out = ad.step(e_next, cache, pos, capture=capture)
        cache = out["cache"]

        # readout state & per-pass post-norm states (last token position)
        if family == "ouro":
            hlist = [h[:, -1, :] for h in out["pass_states"]]  # list R of [B,D]
            pass_normed = torch.stack(hlist, dim=1)             # [B,R,D]
            readout = pass_normed[:, -1, :]                     # [B,D]
            gates = out["gates"]
            if not args.minimal:
                pdf = exit_pdf_from_gates(gates)                    # [B,R]
                exit_pdf_rows[:, :, t] = pdf.cpu().numpy()
                ks = torch.arange(R, device=device, dtype=torch.float32)
                exit_exp_rows[:, t] = (pdf * ks).sum(-1).cpu().numpy()
        elif family == "huginn":
            readout = out["readout"][:, -1, :]
            # pass states = last core block outputs per iteration, passed through ln_f
            ho = out.get("hook_outs", {}) or {}
            cl = ho.get("core_last", [])
            if len(cl) == 0:
                pass_normed = readout[:, None, :].expand(B, R, D)
            else:
                pass_normed = torch.stack([ad.ln_f(h[:, -1, :]).float() for h in cl], dim=1)
            # exit pdf placeholder: uniform (no gates)
            if not args.minimal:
                pdf = torch.full((B, R), 1.0 / R, device=device)
                exit_pdf_rows[:, :, t] = 1.0 / R
                exit_exp_rows[:, t] = (R - 1) / 2.0
        elif family in ("sensenova", "inkling"):
            readout = out["readout"][:, -1, :]
            if family == "sensenova":
                # loop-pass boundary states from per-execution hidden_states, passed through final norm
                hs = out["hidden_states"]
                span = ad.loop_end - ad.loop_start
                bidx = [ad.loop_start + (k + 1) * span for k in range(R)]
                pstates = []
                for idx in bidx:
                    x = hs[idx][:, -1, :]
                    pstates.append(ad.text.norm(x.unsqueeze(1)).squeeze(1).float())
            else:
                # loop-pass boundary states = output of loop block's last layer, passed through final norm
                ho0 = out.get("hook_outs", {}) or {}
                lst_b = ho0.get(("layer", int(ad.loop_end - 1)), [])
                pstates = []
                for x in lst_b[:R]:
                    h = x[:, -1, :] if x.dim() == 3 else x
                    if h.dim() == 2:
                        h = h.unsqueeze(1)
                    pstates.append(ad.text.norm(h).squeeze(1).float())
                if len(pstates) == 0:
                    pstates = [readout.float()] * R
                elif len(pstates) < R:
                    pstates = pstates + [pstates[-1]] * (R - len(pstates))
            pass_normed = torch.stack(pstates, dim=1)  # [B,R,D]
            if not args.minimal:
                pdf = torch.full((B, R), 1.0 / R, device=device)
                exit_pdf_rows[:, :, t] = 1.0 / R
                exit_exp_rows[:, t] = (R - 1) / 2.0
        else:
            raise NotImplementedError(family)

        # response norms (float32)
        ref_r = readout[0].float()
        dr = (readout[1:].float() - ref_r).norm(dim=-1)
        dh_read[:, t] = dr.cpu().numpy()
        hn_read[t] = float(ref_r.norm().item())
        # post-norm pass states
        dp = (pass_normed[1:].float() - pass_normed[0:1].float()).norm(dim=-1)  # [K,R]
        dh_pass[:, :, t] = dp.cpu().numpy()
        hn_pass[:, t] = pass_normed[0].float().norm(dim=-1).cpu().numpy()
        if args.save_states:
            h_ref_read[t] = readout[0].detach().float().cpu().numpy().astype(np.float16)
            if not args.save_readout_only:
                h_ref_pass[:, t, :] = pass_normed[0].detach().float().cpu().numpy().astype(np.float16)
            if h_rows_read is not None:
                h_rows_read[:, t, :] = readout.detach().float().cpu().numpy().astype(np.float16)

        # raw per-layer per-pass states from hooks
        if family == "ouro":
            lo = out.get("layers", {})
            if not args.no_lp:
                for li, l in enumerate(layers):
                    lst = lo[l]
                    # list len R of [B,1,D]
                    st = torch.stack([x[:, -1, :].float() for x in lst], dim=1)  # [B,R,D]
                    dl = (st[1:] - st[0:1]).norm(dim=-1)  # [K,R]
                    dh_lp[:, li, :, t] = dl.cpu().numpy()
                    hn_lp[li, :, t] = st[0].norm(dim=-1).cpu().numpy()
        elif family in ("huginn", "sensenova", "inkling"):
            ho = out.get("hook_outs", {}) or {}
            if not args.no_lp:
                # record probed layers in dh_lp column order (layers list)
                for li, l in enumerate(layers):
                    key = l2key[l]
                    lst = ho.get(key, [])
                    if len(lst) == 0:
                        continue
                    is_loop_layer = (key[0] == "core_block" or
                                     ((family == "sensenova" or family == "inkling") and
                                      key[0] == "layer" and ad.loop_start <= l < ad.loop_end))
                    if is_loop_layer:
                        # loop layer: fires once per recurrent pass
                        st = torch.stack([(x[:, -1, :] if x.dim() == 3 else x).float() for x in lst], dim=1)  # [B,R,D]
                        if st.shape[1] < R:
                            st = torch.cat([st, st[:, -1:].expand(-1, R - st.shape[1], -1)], dim=1)
                        st = st[:, :R]
                        dl = (st[1:] - st[0:1]).norm(dim=-1)  # [K,R]
                        dh_lp[:, li, :, t] = dl.cpu().numpy()
                        hn_lp[li, :, t] = st[0].norm(dim=-1).cpu().numpy()
                    else:
                        # prelude/coda/trailing layer: once per token; record at pass 0, NaN elsewhere
                        x0 = lst[0]
                        st1 = (x0[:, -1, :] if x0.dim() == 3 else x0).float()  # [B,D]
                        ref = st1[0:1]
                        dl = (st1[1:] - ref).norm(dim=-1)  # [K]
                        dh_lp[:, li, 0, t] = dl.cpu().numpy()
                        if R > 1:
                            dh_lp[:, li, 1:, t] = np.nan
                        hn_lp[li, 0, t] = ref[0].norm().item()
                        if R > 1:
                            hn_lp[li, 1:, t] = np.nan

        if args.save_states and not args.save_readout_only:
            def _collapse(v):
                # SenseNova mHC layers expose flattened residual streams [streams*D].
                v = v.float()
                if v.numel() == 2 * D and family == "sensenova":
                    v = v.view(2, D).mean(0)
                return v[:D]
            if family == "ouro":
                lo = out.get("layers", {})
                for li, l in enumerate(layers):
                    lst = lo.get(l, [])
                    if lst:
                        h_ref_layers[li, t] = _collapse(lst[-1][0, -1, :]).cpu().numpy().astype(np.float16)
            elif family in ("huginn", "sensenova", "inkling"):
                ho = out.get("hook_outs", {}) or {}
                for li, l in enumerate(layers):
                    lst = ho.get(l2key[l], [])
                    if lst:
                        h_ref_layers[li, t] = _collapse(lst[-1][0, -1, :]).cpu().numpy().astype(np.float16)

        logits = ad.logits_from_readout(readout)

        if t % 50 == 0:
            m_val = m_ref[t] if not args.minimal else float("nan")
            h_val = ent_ref[t] if not args.minimal else float("nan")
            print(f"step {offset+t}/{offset+steps} m={m_val:.3f} H={h_val:.2f} "
                  f"dh={dh_read[:, t].max():.4g} dhpass_last={dh_pass[:, -1, t].max():.4g} "
                  f"({time.time()-t_start:.0f}s)", flush=True)

    wall = time.time() - t0
    remove_component_hooks(ad)
    npz = dict(
        dh_lp=dh_lp if dh_lp is not None else np.zeros((0,), np.float32),
        hn_lp=hn_lp if hn_lp is not None else np.zeros((0,), np.float32),
        dh_read=dh_read, hn_read=hn_read, dh_pass=dh_pass, hn_pass=hn_pass,
        m_ref=m_ref, ent_ref=ent_ref, top1_ref=top1_ref, top2_ref=top2_ref,
        top1_rows=top1_rows, m_rows=m_rows, ent_rows=ent_rows, flips=flips,
        e_ref=e_ref, fed_ids=fed_ids, sampled_rows=sampled_rows,
        exit_pdf_rows=exit_pdf_rows, exit_exp_rows=exit_exp_rows,
        prompt_ids=pids[0].cpu().numpy(), layers=np.asarray(layers, dtype=np.int64),
        R=np.asarray(R), r=np.asarray(args.r, np.float32), r_eff=np.asarray(r_eff, np.float32),
        dirs=np.asarray(K),
        steps=np.asarray(steps), offset=np.asarray(offset),
    )
    if args.save_states:
        npz["h_ref_read"] = h_ref_read
        if not args.save_readout_only:
            npz["h_ref_pass"] = h_ref_pass
            npz["h_ref_layers"] = h_ref_layers
        if h_rows_read is not None:
            npz["h_rows_read"] = h_rows_read
    npz_path = os.path.join(args.out, "softloop.npz")
    tmp_npz = npz_path + ".tmp.npz"
    if os.path.exists(tmp_npz):
        os.remove(tmp_npz)
    np.savez(tmp_npz, **npz)
    os.replace(tmp_npz, npz_path)
    meta = dict(
        model=os.path.expanduser(args.model), family=family, random_init=bool(args.random_init),
        dtype=args.dtype, R=R, default_R=ad.default_R, prompt=text, prompt_len=P,
        prompt_index=int(args.prompt_index),
        steps=steps, dirs=K, r=args.r, r_eff_median=float(np.median(r_eff)),
        seed=args.seed, direction_mode=args.direction_mode,
        mode=args.mode, temp=args.temp, loop_alpha=args.loop_alpha,
        component=args.component, component_scale=float(args.component_scale),
        component_layers=args.component_layers, ref_file=args.ref_file,
        sample_seed=args.sample_seed, sample_independent=bool(args.sample_independent),
        layers=layers, no_lp=bool(args.no_lp), minimal=bool(args.minimal),
        hidden_size=D, n_layers=n_layers, init_scale=args.init_scale,
        save_readout_only=bool(args.save_readout_only),
        offset=offset, resume_from=args.resume_from,
        wall_s=round(wall, 1),
    )
    meta_path = os.path.join(args.out, "meta.json")
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)
    if args.save_cache:
        cache_path = os.path.join(args.out, "trajectory_cache.pt")
        tmp_cache = cache_path + ".tmp"
        if os.path.exists(tmp_cache):
            os.remove(tmp_cache)
        torch.save({
            "cache": cache, "logits": logits, "offset": offset + steps,
            "prompt_ids": pids[0].cpu().numpy(), "R": R, "r": float(args.r),
            "mode": args.mode, "temp": float(args.temp), "loop_alpha": float(args.loop_alpha),
            "seed": int(args.seed), "prompt_index": int(args.prompt_index),
            "sample_independent": bool(args.sample_independent), "sample_seed": int(args.sample_seed),
        }, tmp_cache)
        os.replace(tmp_cache, cache_path)
    print(f"saved {args.out} wall={wall:.1f}s", flush=True)


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--R", type=int, default=None, help="override loop count / recurrence steps")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--prompt-index", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--dirs", type=int, default=16)
    ap.add_argument("--r", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7101)
    ap.add_argument("--direction-mode", default="dense", choices=["dense", "simplex"])
    ap.add_argument("--mode", default="loop", choices=["ar", "loop", "replay", "crn", "tf"])
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--loop-alpha", type=float, default=1.0,
                    help="LOOP feedback interpolation: alpha*soft expected + (1-alpha)*argmax embedding")
    ap.add_argument("--component", choices=["", "attention", "mlp"], default="",
                    help="residual branch to intervene on after prefill")
    ap.add_argument("--component-scale", type=float, default=1.0)
    ap.add_argument("--component-layers", default="", help="comma-separated layer indices")
    ap.add_argument("--ref-file", default="")
    ap.add_argument("--sample-seed", type=int, default=7)
    ap.add_argument("--sample-independent", action="store_true",
                    help="in CRN mode, sample each perturbed row independently instead of sharing the reference token")
    ap.add_argument("--n-probe", type=int, default=5)
    ap.add_argument("--save-layers", default="", help="comma-separated layer indices")
    ap.add_argument("--no-lp", action="store_true", help="skip per-pass layer responses")
    ap.add_argument("--minimal", action="store_true",
                    help="fast broad-sweep mode: skip margins, entropy, reference embeddings, and exit diagnostics")
    ap.add_argument("--init-scale", type=float, default=0.0,
                    help="huginn init state scale (0=zero deterministic state)")
    ap.add_argument("--save-states", action="store_true",
                    help="save reference-row hidden states for recurrence analysis")
    ap.add_argument("--save-readout-only", action="store_true",
                    help="with --save-states, save only h_ref_read (skip pass/layer state arrays)")
    ap.add_argument("--save-all-rows", action="store_true",
                    help="with --save-states, also save readout states of all rows")
    ap.add_argument("--save-cache", action="store_true",
                    help="save KV/recurrent cache and logits for exact continuation")
    ap.add_argument("--resume-from", default="",
                    help="trajectory_cache.pt from an earlier segment of the same run")
    ap.add_argument("--resume-allow-temp-change", action="store_true",
                    help="allow a temperature intervention when resuming")
    ap.add_argument("--out", required=True)
    return ap


def main():
    args = build_argparser().parse_args()
    ad, family = load_adapter(args.model, args.family, args.dtype, args.R, args.random_init)
    run_job(ad, family, args)


if __name__ == "__main__":
    main()
