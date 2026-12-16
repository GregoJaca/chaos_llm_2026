import os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = os.path.expanduser("~/LLM/models/ByteDance_Ouro-1.4B")
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda").eval()
P = "Explain how ocean currents work and why they matter for climate."
pids = tok(P, return_tensors="pt").input_ids.cuda()
B = 1
with torch.inference_mode():
    out = model.generate(pids, max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0)
    ref = out[0, pids.shape[1]:].tolist()
    print("generate:", ref)
    for use_mask in (False, True):
        o = model.model(input_ids=pids, use_cache=True)
        cache = o[0].past_key_values
        lg = model.lm_head(o[0].last_hidden_state[:, -1, :])
        nid = lg.argmax(-1, keepdim=True)
        outs = [int(nid[0])]
        for t in range(9):
            emb = model.get_input_embeddings()(nid)
            L = pids.shape[1] + t + 1
            pos = torch.tensor([L - 1], device="cuda")
            kw = dict(past_key_values=cache, use_cache=True, cache_position=pos)
            if use_mask:
                kw["attention_mask"] = torch.ones((B, L), dtype=torch.long, device="cuda")
            o = model.model(inputs_embeds=emb, **kw)
            cache = o[0].past_key_values
            lg = model.lm_head(o[0].last_hidden_state[:, -1, :])
            nid = lg.argmax(-1, keepdim=True)
            outs.append(int(nid[0]))
        print("use_mask", use_mask, "match:", outs == ref, outs)
    # full-sequence recompute for first few steps
    seq = pids.clone()
    outs2 = []
    nid = ref[0]
    for t in range(9):
        seq = torch.cat([seq, torch.tensor([[nid]], device="cuda")], 1)
        o = model.model(input_ids=seq, use_cache=False)
        lg = model.lm_head(o[0].last_hidden_state[:, -1, :])
        nid = int(lg.argmax(-1)[0])
        outs2.append(nid)
    print("full recompute match after first:", outs2 == ref[1:], outs2)
