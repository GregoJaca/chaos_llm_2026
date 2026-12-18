import os, sys, time, json, types
import numpy as np
import torch
sys.path.insert(0, os.path.expanduser("~/LLM/chaos_llm_2026/src"))
from chaos_llm.looped.generate import load_adapter, run_job, build_argparser

path = os.path.expanduser("~/LLM/models/sensenova_SenseNova-Loop-9B")
t0=time.time()
ad, family = load_adapter(path, "sensenova", "bfloat16", None, False)
print("loaded", round(time.time()-t0,1), flush=True)
prompt = open("/home/grego/LLM/chaos_llm_2026/prompts_long2.txt", encoding="utf-8").read().splitlines()[0].split("\t",1)[1]
pids = ad.tok(prompt, return_tensors="pt").input_ids.cuda()
P = pids.shape[1]
E = ad.embed_ids(pids)[0].float()
print("P", P, "E norm", float(E.norm()), flush=True)
cap = {"layers_map": {("layer", 4): 4, ("layer", 8): 8, ("layer", 20): 20, ("layer", 28): 28}}
with torch.inference_mode():
    for B in [1, 2, 3, 4]:
        Eb = E[None].expand(B, -1, -1).contiguous().to(ad.embed_dtype)
        print("B", B, "input max diff rows", float((Eb.float()-Eb[0:1].float()).abs().max()), flush=True)
        out = ad.prefill(Eb, attention_mask=torch.ones((B,P), dtype=torch.long, device="cuda"), capture=cap)
        ro = out["readout"][:, -1, :].float()
        print("  readout norms", np.round(ro.norm(dim=-1).cpu().numpy(), 3).tolist(),
              "diff", np.round((ro-ro[0:1]).norm(dim=-1).cpu().numpy(), 4).tolist(), flush=True)
        hs = out["hidden_states"]
        for idx in [0, 4, 28, 52]:
            v = hs[idx][:, -1, :].float()
            print("   hs", idx, v.shape, "norms", np.round(v.norm(dim=-1).cpu().numpy(),2).tolist(),
                  "diff", np.round((v-v[0:1]).norm(dim=-1).cpu().numpy(),3).tolist(), flush=True)
        # hook outputs for layer 20 (mHC layer)
        ho = out["hook_outs"]
        print("   hooks", {str(k): len(v) for k,v in ho.items()}, flush=True)
        for k,v in ho.items():
            if len(v) >= 1:
                o = v[0][:, -1, :].float()
                print("    hook", k, o.shape, "norms", np.round(o.norm(dim=-1).cpu().numpy(),2).tolist(),
                      "diff", np.round((o-o[0:1]).norm(dim=-1).cpu().numpy(),3).tolist(), flush=True)
    # capture None repeated B=3
    Eb = E[None].expand(3, -1, -1).contiguous().to(ad.embed_dtype)
    for rep in range(2):
        out = ad.prefill(Eb, attention_mask=torch.ones((3,P), dtype=torch.long, device="cuda"))
        ro = out["readout"][:, -1, :].float()
        print("nocap rep", rep, "diff", np.round((ro-ro[0:1]).norm(dim=-1).cpu().numpy(), 4).tolist(), flush=True)

# Now run corrected smoke jobs through run_job
jobs = [
  {"mode":"ar","r":0.3,"dirs":4,"steps":40,"R":2,"save_states":True,"no_lp":False,"out":"/home/grego/LLM/looped_runs/sensenova_bf16/smoke/ar_r0.3"},
  {"mode":"loop","r":0.3,"dirs":4,"steps":40,"R":2,"save_states":True,"no_lp":False,"out":"/home/grego/LLM/looped_runs/sensenova_bf16/smoke/loop_r0.3"},
  {"mode":"ar","r":0.0,"dirs":4,"steps":10,"R":2,"save_states":True,"save_all_rows":True,"no_lp":True,"out":"/home/grego/LLM/looped_runs/sensenova_bf16/smoke/ar_r0_k4"},
]
parser = build_argparser()
for job in jobs:
    ns = parser.parse_args(["--model", path, "--prompt", "@prompts_long2.txt", "--out", job["out"]])
    ns.model = path; ns.family = "sensenova"; ns.dtype = "bfloat16"; ns.random_init = False
    for k,v in job.items(): setattr(ns,k,v)
    print("RUNJOB", job["mode"], job["r"], flush=True)
    try:
        run_job(ad, "sensenova", ns)
    except Exception as e:
        import traceback; traceback.print_exc()
