import os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

P = "Explain how ocean currents work and why they matter for climate."

def bench(model, tok, name, B, R, steps=8):
    model.config.total_ut_steps = R
    model.model.total_ut_steps = R
    pids = tok(P, return_tensors="pt").input_ids.cuda()
    Pn = pids.shape[1]
    emb = model.get_input_embeddings()(pids).expand(B, -1, -1).contiguous()
    mask = torch.ones((B, Pn), dtype=torch.long, device="cuda")
    with torch.inference_mode():
        t1 = time.time()
        out = model.model(inputs_embeds=emb, attention_mask=mask, use_cache=True)
        torch.cuda.synchronize()
        t_pre = time.time() - t1
        o, hlist, glist = out
        cache = o.past_key_values
        times = []
        cur = torch.zeros((B, 1, 1), dtype=torch.bfloat16, device="cuda")
        for s in range(steps):
            t1 = time.time()
            pos = torch.tensor([Pn + s], device="cuda")
            e = emb[:, :1, :] + cur * 0.0
            o, hlist, glist = model.model(inputs_embeds=e, past_key_values=cache, use_cache=True,
                                          cache_position=pos)
            cache = o.past_key_values
            logits = model.lm_head(o.last_hidden_state[:, -1, :])
            torch.cuda.synchronize()
            times.append(time.time() - t1)
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"{name} B={B} R={R} prefill={t_pre:.3f}s step_mean={sum(times)/len(times):.3f}s step_min={min(times):.3f}s peak={mem:.1f}GB", flush=True)
    del cache, o, hlist, glist
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

if __name__ == "__main__":
    for name in ["ByteDance_Ouro-1.4B", "ByteDance_Ouro-2.6B"]:
        path = os.path.expanduser("~/LLM/models/" + name)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda").eval()
        print(name, "loaded", round(time.time()-t0,1), flush=True)
        for B in [1, 9, 17]:
            for R in [4, 8]:
                try:
                    bench(model, tok, name, B, R)
                except Exception as e:
                    print("ERR", name, B, R, repr(e)[:300], flush=True)
        del model
        torch.cuda.empty_cache()
