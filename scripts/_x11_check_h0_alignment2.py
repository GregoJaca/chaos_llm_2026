import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL = "/u0/grego/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
FILES = {
    "linguistics": "/u0/grego/LLM/rp_extracted/ar_existing/ds15/ar_long_traj4/linguistics_syntax.npz",
    "pecs": "/u0/grego/LLM/rp_extracted/pecs_ds15/interstellar_propulsion_review.npz",
}
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda", local_files_only=True)
model.eval()
emb = model.get_input_embeddings()
for name, path in FILES.items():
    d = np.load(path, allow_pickle=True)
    p = torch.as_tensor(d["prompt_ids"].astype(np.int64), device="cuda")
    g = torch.as_tensor(d["gen_ids"].astype(np.int64), device="cuda")
    P, T = int(p.numel()), int(g.numel())
    seq = torch.cat([p, g[:-1]], dim=0).unsqueeze(0)
    E0 = emb(seq).detach()
    h0 = E0[0, P - 1 : P - 1 + T, :].to(torch.float16).cpu().numpy()
    with torch.no_grad():
        o = model(inputs_embeds=E0, output_hidden_states=True, use_cache=False)
    h1 = o.hidden_states[1][0, P - 1 : P - 1 + T, :].to(torch.float16).cpu().numpy()
    hL = o.hidden_states[-1][0, P - 1 : P - 1 + T, :].to(torch.float16).cpu().numpy()
    print("===", name, "P", P, "T", T)
    for label, comp in [("h_first", h1), ("h_last", hL)]:
        ref = d.get(label)
        if ref is None: continue
        diff = np.abs(ref.astype(np.float32) - comp.astype(np.float32))
        print(label, "max", float(diff.max()), "mean", float(diff.mean()))
    if "h_layer0" in d.files:
        ref = d["h_layer0"].astype(np.float32)
        diff = np.abs(ref - h0.astype(np.float32))
        print("h_layer0", "max", float(diff.max()), "mean", float(diff.mean()))
    np.savez_compressed(f"/u0/grego/LLM/rp_paper_analysis/layer0_{name}.npz", h_layer0=h0)
