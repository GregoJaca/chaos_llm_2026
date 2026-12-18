"""Generate ultrafine queues near the float32 perturbation-resolution limit."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "ultrafine_config.json").read_text(encoding="utf-8"))
RUNS = "/home/grego/LLM/looped_runs"
for tag in ["ouro14_fp32", "ouro26_fp32", "huginn_fp32", "sensenova_fp32", "inkling_fp32", "inkling_base_fp32"]:
    c = CFG[tag]
    rows = []
    for r in c["radii"]:
        for mode in ("ar", "loop"):
            rows.append(dict(mode=mode, prompt="@prompts_long2.txt", prompt_index=0,
                             steps=CFG["steps"], dirs=CFG["dirs"], R=c["R"], r=float(r),
                             seed=CFG["seed"], temp=CFG["temp"], no_lp=True, save_states=False,
                             out=f"{RUNS}/{tag}/p0/ultrafine_r/r{r:g}/{mode}"))
    p = HERE / f"ultrafine_{tag}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(p.name, len(rows))
