import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.expanduser("~/LLM/chaos_llm_2026/src"))
from chaos_llm.looped.adapters import OuroAdapter
from transformers import AutoTokenizer, AutoModelForCausalLM

path = os.path.expanduser("~/LLM/models/ByteDance_Ouro-1.4B")
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
text = open(os.path.expanduser("~/LLM/chaos_llm_2026/prompts_long2.txt")).read().splitlines()[0].split("\t",1)[1]
pids = tok(text, return_tensors="pt").input_ids.cuda()
P = pids.shape[1]
print("P", P)

for dt in [torch.float32, torch.bfloat16]:
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=dt, device_map="cuda", local_files_only=True).eval()
    ad = OuroAdapter(model, tok, path)
    R = 4
    ad.set_R(R)
    with torch.inference_mode():
        gen = model.generate(pids, max_new_tokens=30, do_sample=False, eos_token_id=None, pad_token_id=0)[0, P:].cpu().numpy()
        # batch of rows: 0 ref, 1 identical copy (r=0), 2 perturbed r=0.1
        B = 3
        E0 = ad.embed_ids(pids)[0].float()
        Eb = E0[None].expand(B, -1, -1).clone()
        rng = np.random.default_rng(7101 + 20250000)
        U = rng.standard_normal((P * ad.hidden_size,), dtype=np.float32)
        U /= np.linalg.norm(U)
        Eb[2] += torch.as_tensor(U.reshape(P, -1) * 0.1, device="cuda")
        Eb = Eb.to(ad.embed_dtype)
        mask = torch.ones((B, P), dtype=torch.long, device="cuda")
        out = ad.prefill(Eb, attention_mask=mask)
        cache = out["cache"]
        readout = out["readout"][:, -1, :]
        logits = ad.logits_from_readout(readout)
        ds = []
        top1 = []
        for t in range(30):
            am = torch.argmax(logits, -1)
            top1.append(am.cpu().numpy())
            # compare ref logits with single-row? use same
            e_next = ad.embed_ids(am[:, None])
            out = ad.step(e_next, cache, P + t)
            cache = out["cache"]
            readout = out["readout"][:, -1, :]
            logits = ad.logits_from_readout(readout)
            # response dh readout norm at t
            dr0 = (readout[1].float() - readout[0].float()).norm().item()
            dr2 = (readout[2].float() - readout[0].float()).norm().item()
            ds.append((dr0, dr2, readout[0].float().norm().item()))
    top1 = np.stack(top1, 1)  # [B, 30]
    print(dtype_name := str(dt), "load+run", round(time.time()-t0,1), "s")
    print("greedy match ref:", int((top1[0] == gen).sum()), "/30; copy match:", int((top1[1] == gen).sum()), "; match ref-copy:", int((top1[0]==top1[1]).sum()))
    print("generate:", gen[:10], "ours:", top1[0, :10])
    ds = np.array(ds)
    print("dh copy(r=0) first5:", ds[:5, 0], "max:", ds[:, 0].max())
    print("dh pert(r=0.1) first5:", ds[:5, 1], "last5:", ds[-5:, 1], "ref norm:", ds[0, 2])
    del model
    torch.cuda.empty_cache()
