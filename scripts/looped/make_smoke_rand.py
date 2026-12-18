"""Generate tiny random-init smoke queues for all configured models."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(HERE, "main_config.json")))
for tag, m in cfg["models"].items():
    p = os.path.join(HERE, f"smoke_rand_{tag}.jsonl")
    with open(p, "w", newline="\n") as f:
        for mode in ["ar", "loop"]:
            job = dict(mode=mode, prompt=cfg["prompts"], prompt_index=0, steps=5, dirs=2,
                       R=int(m["R"]), r=float(m["r"]), seed=int(cfg["seed"]),
                       temp=float(cfg["temp"]), no_lp=True, save_states=True,
                       save_layers=",".join(str(x) for x in m["layers"][:3]),
                       out=f"{cfg['runs_root']}/{tag}/rand_smoke/{mode}")
            f.write(json.dumps(job) + "\n")
    print("wrote", p)
