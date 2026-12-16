import os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, os.path.expanduser("~/LLM/chaos_llm_2026/src"))
from chaos_llm.looped.adapters import SenseNovaAdapter

path = os.path.expanduser("~/LLM/models/sensenova_SenseNova-Loop-9B")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
print("tok", type(tok).__name__, "load", round(time.time()-t0, 1), flush=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                             device_map="cuda", local_files_only=True, low_cpu_mem_usage=True).eval()
print("model loaded", round(time.time()-t0, 1), "s; mem", round(torch.cuda.memory_allocated()/1e9, 1), "GB", flush=True)
ad = SenseNovaAdapter(model, tok, path)
print("adapter n_layers", ad.n_layers, "hidden", ad.hidden_size, "default_R", ad.default_R,
      "loop", ad.loop_start, ad.loop_end, "plan", len(ad.text._loop_plan), flush=True)
txt = "Explain how ocean currents work and why they matter for climate."
pids = tok(txt, return_tensors="pt").input_ids.cuda()
P = pids.shape[1]
print("prompt len", P, pids[0, :8].tolist(), flush=True)
E = ad.embed_ids(pids)
cap = {"layers_map": {("layer", 4): 4, ("layer", 20): 20, ("layer", 28): 28}}
with torch.inference_mode():
    t1 = time.time()
    o = ad.prefill(E, attention_mask=torch.ones((1, P), dtype=torch.long, device="cuda"), capture=cap)
    torch.cuda.synchronize()
    print("prefill", round(time.time()-t1, 2), "s; readout", tuple(o["readout"].shape),
          "hs", len(o["hidden_states"]), "cache", o["cache"].get_seq_length(),
          "hooks", {k: len(v) for k, v in o["hook_outs"].items()}, flush=True)
    readout = o["readout"][:, -1, :]
    logits = ad.logits_from_readout(readout)
    print("logits", tuple(logits.shape), "top", torch.topk(logits[0], 5).indices.tolist(), flush=True)
    # incremental 5 tokens
    cache = o["cache"]
    outs = []
    for t in range(5):
        nid = torch.argmax(logits, -1)
        outs.append(int(nid[0]))
        e = ad.embed_ids(nid[:, None])
        o = ad.step(e, cache, P + t, capture=cap)
        cache = o["cache"]
        logits = ad.logits_from_readout(o["readout"][:, -1, :])
    print("incremental outs", outs, "cache len", cache.get_seq_length(),
          "hooks step", {k: len(v) for k, v in o["hook_outs"].items()}, flush=True)
    # full recompute
    ids = torch.cat([pids, torch.tensor([outs[:4]], device="cuda")], dim=1)
    o2 = ad.prefill(ad.embed_ids(ids), attention_mask=torch.ones((1, ids.shape[1]), dtype=torch.long, device="cuda"))
    lg2 = ad.logits_from_readout(o2["readout"]).float()
    outs2 = torch.argmax(lg2[:, P-1:], -1)[0].tolist()
    print("recompute outs", outs2, "match", outs2[:4] == outs[:4], flush=True)
    # expected embedding
    probs = torch.softmax(logits, -1)
    ee = ad.expected_embedding(probs)
    print("expected emb", tuple(ee.shape), ee.dtype, flush=True)
    # R=3 override
    ad.set_R(3)
    o3 = ad.prefill(E, attention_mask=torch.ones((1, P), dtype=torch.long, device="cuda"))
    print("R=3 plan", len(ad.text._loop_plan), "hs", len(o3["hidden_states"]),
          "cache", o3["cache"].get_seq_length(), "readout", tuple(o3["readout"].shape), flush=True)
print("peak mem", round(torch.cuda.max_memory_allocated()/1e9, 1), "GB", flush=True)
