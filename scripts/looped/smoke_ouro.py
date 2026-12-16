import os, sys, time, json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/LLM/models/ByteDance_Ouro-1.4B")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print("tok", type(tok), tok.vocab_size, getattr(tok, "bos_token_id", None), getattr(tok, "eos_token_id", None))
cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
print("cfg", cfg.model_type, cfg.hidden_size, cfg.num_hidden_layers, cfg.total_ut_steps, cfg.vocab_size)
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda")
model.eval()
print("loaded", time.time() - t0, "GPU mem GB", torch.cuda.memory_allocated() / 1e9)

P = "Explain how ocean currents work and why they matter for climate."
pids = tok(P, return_tensors="pt").input_ids.cuda()
print("prompt len", pids.shape[1])
with torch.inference_mode():
    t1 = time.time()
    out = model.generate(pids, max_new_tokens=20, do_sample=False, eos_token_id=None, pad_token_id=0)
    print("generate 20 tok", time.time() - t1, "s")
    print(tok.decode(out[0, pids.shape[1]:]))
    # full forward, capture hidden per UT step & per layer
    t1 = time.time()
    res = model.model(input_ids=pids, use_cache=False)
    print("model forward", time.time() - t1, "out type", type(res), len(res))
    o, hs_list, gate_list = res
    print("hidden per UT step:", len(hs_list), [tuple(h.shape) for h in hs_list])
    print("gates:", [tuple(g.shape) for g in gate_list])
    # check exit pdf at last token
    gl = torch.stack([g[:, -1, 0] for g in gate_list], -1)
    lam = torch.sigmoid(gl)
    rem = torch.ones_like(lam[..., 0]); pdf = []
    for i in range(lam.shape[-1]):
        if i < lam.shape[-1] - 1:
            pdf.append(lam[..., i] * rem); rem = rem * (1 - lam[..., i])
        else:
            pdf.append(rem)
    print("exit pdf last token:", torch.stack(pdf, -1))
    # logits from different UT steps
    lm = model.lm_head
    for k in range(len(hs_list)):
        lg = lm(hs_list[k][:, -1, :])
        top = torch.topk(lg, 3)
        print("ut", k, "top3", top.indices.tolist(), top.values.float().tolist())

    # incremental with cache
    t1 = time.time()
    cache = None
    outs = []
    with torch.inference_mode():
        o = model.model(input_ids=pids, use_cache=True)
        cache = o[0].past_key_values
        print("prefill cache type", type(cache), "ut", model.model.total_ut_steps)
        lg = model.lm_head(o[0].last_hidden_state[:, -1, :])
        nid = lg.argmax(-1, keepdim=True)
        outs.append(int(nid[0]))
        for t in range(10):
            emb = model.get_input_embeddings()(nid)
            pos = torch.tensor([pids.shape[1] + t], device="cuda")
            o = model.model(inputs_embeds=emb, past_key_values=cache, use_cache=True, cache_position=pos)
            cache = o[0].past_key_values
            lg = model.lm_head(o[0].last_hidden_state[:, -1, :])
            nid = lg.argmax(-1, keepdim=True)
            outs.append(int(nid[0]))
    print("incremental 10 tok", time.time() - t1, "s", "match generate:", outs == out[0, pids.shape[1]:pids.shape[1] + 10].tolist())

    # override total_ut_steps
    model.config.total_ut_steps = 8
    model.model.total_ut_steps = 8
    o = model.model(input_ids=pids, use_cache=False)
    print("UT=8 hidden steps", len(o[1]))
    model.config.total_ut_steps = 4
    model.model.total_ut_steps = 4
print("done", time.time() - t0)
