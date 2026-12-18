import os, sys, time, torch
sys.path.insert(0, os.path.expanduser("~/LLM/chaos_llm_2026/src"))
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, Inkling2LoopForConditionalGeneration

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/LLM/models/thinkingmachines_Inkling-2-Mini")
t0 = time.time()
print("loading tokenizer", flush=True)
try:
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    print("tok", type(tok).__name__, round(time.time()-t0, 1), flush=True)
except Exception as e:
    print("AutoTokenizer fail", repr(e)[:300], flush=True)
    raise
lines = open("/home/grego/LLM/chaos_llm_2026/prompts_long2.txt", encoding="utf-8").read().splitlines()
prompt = lines[0].split("\t", 1)[1]
ids = tok(prompt, return_tensors="pt").input_ids
print("prompt ids", tuple(ids.shape), ids[0, :10].tolist(), flush=True)
t0 = time.time()
cfg = AutoConfig.from_pretrained(path, local_files_only=True)
print("config", type(cfg).__name__, cfg.model_type, "text", type(cfg.text_config).__name__,
      "loop", cfg.text_config.loop_layer_index_start, cfg.text_config.loop_layer_index_end,
      cfg.text_config.loop_num_passes, cfg.text_config.total_num_hidden_layers, flush=True)
model = Inkling2LoopForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                               local_files_only=True, low_cpu_mem_usage=True).eval()
print("loaded", type(model).__name__, round(time.time()-t0, 1), "s; mem",
      round(torch.cuda.memory_allocated()/1e9, 2), "GB", flush=True)
print("attrs", [a for a in ["model", "lm_head", "logit_softcap", "config"] if hasattr(model, a)], flush=True)
text = model.model.language_model
print("text attrs", type(text).__name__, "layers", len(text.layers), "hidden", text.config.hidden_size, flush=True)
print("emb layer", type(text.embed_tokens).__name__, "norm", type(text.norm).__name__, flush=True)

ids = ids.cuda()
P = ids.shape[1]
with torch.inference_mode():
    t0 = time.time()
    out = model(input_ids=ids, use_cache=True)
    torch.cuda.synchronize()
    print("prefill", round(time.time()-t0, 2), "s logits", tuple(out.logits.shape),
          "cache layers", len(out.cache.layers), "last", out.logits[0, -1].topk(5).indices.tolist(), flush=True)
    nid = out.logits[:, -1].argmax(-1)
    cache = out.cache
    outs = [int(nid[0])]
    pos0 = P
    for t in range(4):
        t0 = time.time()
        out = model(input_ids=nid[:, None], past_key_values=cache, use_cache=True)
        cache = out.past_key_values if hasattr(out, "past_key_values") else out.cache
        nid = out.logits[:, -1].argmax(-1)
        outs.append(int(nid[0]))
        print("step", t, round(time.time()-t0, 2), "s cache", len(cache.layers), flush=True)
    print("inc outs", outs, flush=True)
    # full recompute
    allids = torch.cat([ids, torch.tensor([outs[:4]], device="cuda")], dim=1)
    o2 = model(input_ids=allids, use_cache=False)
    outs2 = o2.logits[:, P-1:].argmax(-1)[0].tolist()
    print("recompute", outs2, "match", outs2[:4] == outs[:4], flush=True)
    # hooks on layers
    caps = {}
    hs = []
    def mk(name):
        def h(mod, inp, out):
            hs.append((name, tuple(out.shape) if torch.is_tensor(out) else type(out).__name__))
        return h
    handles = []
    for l in [0, 5, 6, 17, 18, 23]:
        handles.append(text.layers[l].register_forward_hook(mk(f"layer{l}")))
    o3 = model(input_ids=ids[:, :4], use_cache=False)
    for h in handles:
        h.remove()
    print("hook calls", [(n, hs.count((n, s))) for n, s in [("layer0", (1, 4, 2304)), ("layer5", (1, 4, 2304)), ("layer6", (1, 4, 2304)), ("layer17", (1, 4, 2304)), ("layer18", (1, 4, 2304)), ("layer23", (1, 4, 2304))]], flush=True)
    print("raw hook seq", hs[:20], flush=True)
    # try output hidden states
    o4 = model(input_ids=ids[:, :4], use_cache=False, output_hidden_states=True)
    print("hs len", None if o4.hidden_states is None else len(o4.hidden_states), flush=True)
    # embeddings test: direct lookup vs model
    E = text.embed_tokens(ids)
    print("embed", tuple(E.shape), E.dtype, "norm", float(E[0, 0].float().norm()), flush=True)
    o5 = model(inputs_embeds=E, use_cache=False)
    print("inputs_embeds logits", tuple(o5.logits.shape), "maxdiff", float((o5.logits - out.logits).abs().max()) if out.logits.shape == o5.logits.shape else "n/a", flush=True)
    # lm head softcap
    hid = text(input_ids=ids[:, :4], use_cache=False).last_hidden_state
    lg = model.logit_softcap(model.lm_head(hid).float())
    print("softcap logits", tuple(lg.shape), flush=True)
print("peak mem", round(torch.cuda.max_memory_allocated()/1e9, 2), "GB", flush=True)
