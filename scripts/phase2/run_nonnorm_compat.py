"""Principal angles between top singular vectors of consecutive blocks.

Compatibility version of run_nonnorm.py: it only computes the `angles` array
(what the rotation figure uses), builds no causal mask (the attention falls back
to its own causal path), and passes only the kwargs each layer actually accepts,
so it works for fused-MLP, hybrid and SSM models alike.

    python scripts/phase2/run_nonnorm_compat.py --model M --run results/long2/<tag>/p1/TF \
        --tokens 16,50,123,143,200 --out results/nonnorm/<tag>_w4096
"""
import argparse
import inspect
import json
import os
import time

import numpy as np
import torch
from torch.func import jvp, vjp

from chaos_llm.protocol import full_embeddings, get_layers, load_model, save_json, set_window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokens", default="16,50,123,143,200")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = np.load(os.path.join(args.run, "a1.npz"))
    meta = json.load(open(os.path.join(args.run, "meta.json")))
    pids = torch.tensor(d["prompt_ids"])[None].cuda()
    gids = torch.tensor(d["gen_ids"])[None].cuda()
    P = int(meta["prompt_len"])
    toks = [int(x) for x in args.tokens.split(",")]

    model, tok, _ = load_model(args.model, dtype=args.dtype, attn="eager")
    set_window(model, meta["window"])
    E = full_embeddings(model, pids, gids)
    L = E.shape[1]
    with torch.inference_mode():
        o = model(inputs_embeds=E,
                  attention_mask=torch.ones((1, L), dtype=torch.long, device="cuda"),
                  output_hidden_states=True, use_cache=False)
    H0 = o.hidden_states[0]
    D = H0.shape[-1]
    blocks = get_layers(model)
    nL = len(blocks)
    pos_ids = torch.arange(L, device="cuda")[None]
    # the backbone is .model for Qwen/Llama-style models, .gpt_neox for Pythia
    # and .backbone for Mamba; fall back to the top module
    base = None
    for attr in ("model", "gpt_neox", "backbone"):
        base = getattr(model, attr, None)
        if base is not None:
            break
    if base is None:
        base = model
    pe = None
    if hasattr(base, "rotary_emb"):
        pe = base.rotary_emb(H0, pos_ids)
    fwd_params = set(inspect.signature(blocks[0].forward).parameters)

    def call(layer, H):
        kw = {}
        if "position_ids" in fwd_params:
            kw["position_ids"] = pos_ids
        if pe is not None and "position_embeddings" in fwd_params:
            kw["position_embeddings"] = pe
        if "use_cache" in fwd_params:
            kw["use_cache"] = False
        return layer(H, **kw)[0]

    def vecfunc(l, t):
        layer = blocks[l]
        H = o.hidden_states[l].clone()

        def f(Hin):
            y = call(layer, Hin)
            # some hybrid layers return (T, D) even for a (1, T, D) input
            return y.unsqueeze(0) if y.dim() == 2 else y

        def jv(v):
            V = torch.zeros_like(H)
            V[0, P + t] = v
            with torch.no_grad():
                _, dy = jvp(f, (H,), (V,))
            return dy[0, P + t]

        def jtv(u):
            U = torch.zeros_like(H)
            U[0, P + t] = u
            _, vjp_fn = vjp(f, H)
            (V,) = vjp_fn(U)
            return V[0, P + t]

        return jv, jtv

    def power(l, t, iters):
        jv, jtv = vecfunc(l, t)
        v = torch.randn(D, device="cuda")
        v /= v.norm()
        try:
            for _ in range(iters):
                u = jv(v)
                w = jtv(u)
                v = w / (w.norm() + 1e-30)
            return v
        except Exception as exc:
            # Some hybrid / SSM layers have in-place ops that break the VJP.
            # Fall back to a JVP-only randomized range finder: with
            # Y = J Omega, Q R = qr(Y) and R = U S V^T, the top right singular
            # vector of J is approximately Omega V[:, 0].
            print("  vjp unavailable (%s); JVP-only fallback" % type(exc).__name__,
                  flush=True)
            k = 8
            Om = torch.randn(D, k, device="cuda")
            Y = torch.stack([jv(Om[:, i]) for i in range(k)], 1)
            _Q, Rm = torch.linalg.qr(Y)
            _U, _S, Vt = torch.linalg.svd(Rm)
            v = Om @ Vt[0]
            return v / (v.norm() + 1e-30)

    t0 = time.time()
    angles = np.full((len(toks), nL - 1), np.nan, np.float32)
    for ti, t in enumerate(toks):
        vecs = [power(l, t, args.iters).detach().float().cpu().numpy()
                for l in range(nL)]
        for l in range(nL - 1):
            c = abs(float(np.dot(vecs[l], vecs[l + 1])))
            c = min(1.0, max(-1.0, c))
            angles[ti, l] = np.degrees(np.arccos(c))
        print("token", t, "median angle", float(np.nanmedian(angles[ti])),
              flush=True)

    np.savez(os.path.join(args.out, "nonnorm.npz"), angles=angles,
             tokens=np.asarray(toks), layers=np.arange(nL - 1),
             n_layers=nL)
    save_json(os.path.join(args.out, "meta.json"),
              dict(run=args.run, tokens=toks, n_layers=nL, model=args.model,
                   elapsed_sec=round(time.time() - t0, 1),
                   source="run_nonnorm_compat"))
    print("saved", args.out, "elapsed", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
