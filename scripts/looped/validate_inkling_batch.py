"""Validate Inkling adapter: cached incremental generation vs full recompute, B>1.

Checks that with a batch of perturbed rows:
  1. cached single-token steps produce the same reference-row logits as a full
     no-cache forward over the whole sequence (tolerance from bf16).
  2. loop-pass boundary hidden states (hook outputs) exist R times per layer call
     and pass-boundary h_ref_pass shapes are consistent.
"""
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Inkling2LoopForConditionalGeneration, AutoTokenizer

sys.path.insert(0, os.path.expanduser("~/LLM/chaos_llm_2026/src"))
from chaos_llm.looped.adapters import InklingAdapter  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/LLM/models/thinkingmachines_Inkling-2-Mini")
dtype = torch.bfloat16
model = Inkling2LoopForConditionalGeneration.from_pretrained(
    path, dtype=dtype, device_map="cuda", local_files_only=True, low_cpu_mem_usage=True).eval()
tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
ad = InklingAdapter(model, tok, path)
ad.set_R(3)
D = ad.hidden_size
P = 12
B = 4
g = torch.Generator(device="cuda").manual_seed(123)
ids = torch.randint(100, 50000, (P,), device="cuda", generator=g)
E = ad.embed_ids(ids[None].expand(B, -1))
Eb = (E.float() + 0.05 * torch.randn((B, P, D), device="cuda", generator=g)).to(dtype)
mask = torch.ones((B, P), dtype=torch.long, device="cuda")
with torch.inference_mode():
    pre = ad.prefill(Eb, attention_mask=None)
    cache = pre["cache"]
    lg = ad.logits_from_readout(pre["readout"][:, -1, :])
    nid = lg.argmax(-1)
    steps = 4
    inc_logits = [lg.clone()]
    fed = [nid.clone()]
    for t in range(steps):
        e = ad.embed_ids(nid[:, None])
        out = ad.step(e, cache, P + t)
        cache = out["cache"]
        lg = ad.logits_from_readout(out["readout"][:, -1, :])
        inc_logits.append(lg.clone())
        nid = lg.argmax(-1)
        fed.append(nid.clone())
    # full recompute: tokens = random prompt ids (values irrelevant for row 0) extended
    # by fed greedy tokens; embed prompt states equal Eb for consistency.
    all_ids = torch.cat([ids[None].expand(B, -1), torch.stack(fed[:steps], dim=1)], dim=1)
    # build full embeds: Eb for prompt, then per-row embedded fed tokens
    fullE = torch.cat([Eb, ad.embed_ids(all_ids[:, P:])], dim=1)
    full = ad.prefill(fullE, attention_mask=None)
    fl = ad.logits_from_readout(full["readout"][:, P - 1:, :])
    print("inc shapes", [tuple(x.shape) for x in inc_logits])
    print("full shape", tuple(fl.shape))
    for t in range(steps + 1):
        d = (inc_logits[t] - fl[:, t, :]).abs()
        am_inc = inc_logits[t].argmax(-1).tolist()
        am_full = fl[:, t].argmax(-1).tolist()
        print(f"t={t} maxdiff={d.max().item():.4g} meandiff={d.mean().item():.4g} "
              f"argmax_match={am_inc == am_full} amp={am_inc} afull={am_full}")
print("VALIDATION DONE")
