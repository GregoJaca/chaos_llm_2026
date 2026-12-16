import os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.expanduser("~/LLM/chaos_llm_2026/src"))
from transformers import AutoTokenizer, AutoModelForCausalLM

path = os.path.expanduser("~/LLM/models/tomg-group-umd_huginn-0125")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
print("loaded", round(time.time()-t0,1), "s; emb_scale", model.emb_scale, "mem", round(torch.cuda.memory_allocated()/1e9,2), flush=True)
text = "Explain how ocean currents work and why they matter for climate."
pids = tok(text, return_tensors="pt").input_ids.cuda()
P = pids.shape[1]
R = 8
with torch.inference_mode():
    # generate with zero init
    try:
        gen = model.generate(pids, max_new_tokens=8, do_sample=False, eos_token_id=None, pad_token_id=65509, num_steps=R, init_scale=0.0)
        print("generate zero-init ok:", gen[0, P:].tolist(), flush=True)
    except Exception as e:
        print("generate zero-init failed:", repr(e)[:300], flush=True)
        gen = None
    # manual incremental with zero init states, B=3
    B = 3
    emb = model.transformer.wte(pids)[0][None].expand(B, -1, -1).clone()
    emb_l0 = emb * model.emb_scale
    # zero states
    s_prompt = torch.zeros((B, P, model.config.n_embd), dtype=torch.bfloat16, device="cuda")
    kw = dict(input_ids=torch.zeros((B, P), dtype=torch.long, device="cuda"), input_embeds=emb,
              input_states=s_prompt, use_cache=True, num_steps=R,
              output_details={"return_logits": True, "return_latents": True, "return_head": True, "return_stats": False})
    o = model(**kw)
    cache = o.past_key_values
    nid = torch.argmax(o.logits[:, -1, :], dim=-1)
    outs = [nid[0].item()]
    print("prefill logits", o.logits.shape, "cache type", type(cache).__name__, "seq_len", cache.get_seq_length(), flush=True)
    for t in range(7):
        e = model.transformer.wte(nid[:, None])
        s0 = torch.zeros((B, 1, model.config.n_embd), dtype=torch.bfloat16, device="cuda")
        kw = dict(input_ids=torch.zeros((B, 1), dtype=torch.long, device="cuda"), input_embeds=e,
                  input_states=s0, past_key_values=cache, use_cache=True, num_steps=R,
                  position_ids=torch.tensor([[P + t]], dtype=torch.long, device="cuda"),
                  output_details={"return_logits": True, "return_latents": True, "return_head": True, "return_stats": False})
        o = model(**kw)
        cache = o.past_key_values
        nid = torch.argmax(o.logits[:, -1, :], dim=-1)
        outs.append(nid[0].item())
    print("manual outs:", outs[:8], "match generate:", gen is not None and outs == gen[0, P:].tolist(), flush=True)
    # full recompute match for first 8 tokens using manual outs
    ids = torch.cat([pids, torch.tensor([outs[:7]], device="cuda")], dim=1)
    E = model.transformer.wte(ids)
    s0 = torch.zeros((1, ids.shape[1], model.config.n_embd), dtype=torch.bfloat16, device="cuda")
    o2 = model(input_ids=ids, input_embeds=E, input_states=s0, num_steps=R,
               output_details={"return_logits": True, "return_latents": True, "return_head": False, "return_stats": False})
    outs2 = torch.argmax(o2.logits[:, P-1:], dim=-1)[0].tolist()
    print("full recompute outs:", outs2[:8], "match manual:", outs2[:7] == outs[:7], flush=True)
    # timing B=17 R=32
    B = 17
    emb = model.transformer.wte(pids)[0][None].expand(B, -1, -1).clone()
    s_prompt = torch.zeros((B, P, model.config.n_embd), dtype=torch.bfloat16, device="cuda")
    t1 = time.time()
    o = model(input_ids=torch.zeros((B, P), dtype=torch.long, device="cuda"), input_embeds=emb,
              input_states=s_prompt, use_cache=True, num_steps=32,
              output_details={"return_logits": True, "return_latents": True, "return_head": True, "return_stats": False})
    torch.cuda.synchronize()
    print("prefill B=17 R=32", round(time.time()-t1,3), "s; peak", round(torch.cuda.max_memory_allocated()/1e9,1), "GB", flush=True)
    cache = o.past_key_values
    ts = []
    for t in range(5):
        e = model.transformer.wte(torch.full((B, 1), 100, dtype=torch.long, device="cuda"))
        s0 = torch.zeros((B, 1, model.config.n_embd), dtype=torch.bfloat16, device="cuda")
        t1 = time.time()
        o = model(input_ids=torch.zeros((B, 1), dtype=torch.long, device="cuda"), input_embeds=e,
                  input_states=s0, past_key_values=cache, use_cache=True, num_steps=32,
                  position_ids=torch.tensor([[P + t]], dtype=torch.long, device="cuda"),
                  output_details={"return_logits": True, "return_latents": True, "return_head": True, "return_stats": False})
        cache = o.past_key_values
        torch.cuda.synchronize()
        ts.append(time.time() - t1)
    print("step B=17 R=32", round(sum(ts)/len(ts),3), "s; peak", round(torch.cuda.max_memory_allocated()/1e9,1), "GB", flush=True)
