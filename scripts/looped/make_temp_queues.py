"""Generate LOOP feedback-temperature queues."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "temp_config.json").read_text(encoding="utf-8"))
RUNS = "/home/grego/LLM/looped_runs"
for tag in ["ouro14_fp32", "ouro26_fp32", "huginn_fp32"]:
    c = CFG[tag]
    rows = []
    for temp in CFG["temperatures"]:
        for r in c["radii"]:
            rows.append(dict(mode="loop", prompt="@prompts_long2.txt", prompt_index=0,
                             steps=CFG["steps"], dirs=CFG["dirs"], R=c["R"], r=float(r),
                             seed=CFG["seed"], temp=float(temp), no_lp=True, save_states=False,
                             out=f"{RUNS}/{tag}/p0/temp_sweep/T{temp:g}/r{r:g}/loop"))
    p = HERE / f"temp_{tag}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(p.name, len(rows))
