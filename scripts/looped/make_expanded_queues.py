"""Generate queues for the expanded, less-saturated looped-LM campaign."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "expanded_config.json").read_text(encoding="utf-8"))
RUNS = "/home/grego/LLM/looped_runs"
MODELS = "/home/grego/LLM/models"


def fmt(x):
    return f"{float(x):g}"


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(path.name, len(rows))


def base_job(tag, mode, out, *, r, R, steps, dirs, prompt_index=0, save_states=False,
             no_lp=True, ref_file=""):
    row = dict(mode=mode, prompt="@prompts_long2.txt", prompt_index=prompt_index,
               steps=steps, dirs=dirs, R=R, r=float(r), seed=CFG["seed"], temp=CFG["temp"],
               no_lp=no_lp, save_states=save_states, out=out)
    if ref_file:
        row["ref_file"] = ref_file
    return row


def main():
    for tag, c in CFG["fine"].items():
        rows = []
        for r in c["radii"]:
            for mode in ("ar", "loop"):
                # The ultrafine grid already covers the interesting small-r
                # LOOP transition for Ouro/Huginn. Avoid re-measuring the same
                # saturated LOOP corner at every larger fine-grid radius.
                if mode == "loop" and tag in ("ouro14_fp32", "ouro26_fp32", "huginn_fp32") and r not in (0.0, max(c["radii"])):
                    continue
                out = f"{RUNS}/{tag}/p0/fine_r/r{fmt(r)}/{mode}"
                rows.append(base_job(tag, mode, out, r=r, R=c["R"], steps=c["steps"],
                                     dirs=c["dirs"], prompt_index=c["prompt_index"]))
        write_jsonl(HERE / f"fine_{tag}.jsonl", rows)
        smoke = []
        for mode in ("ar", "loop"):
            out = f"{RUNS}/{tag}/fine_smoke/{mode}"
            smoke.append(base_job(tag, mode, out, r=c["radii"][-1], R=c["R"],
                                  steps=5, dirs=2, prompt_index=c["prompt_index"]))
        write_jsonl(HERE / f"fine_smoke_{tag}.jsonl", smoke)

    m = CFG["inkling_match"]
    model_for = {
        "inkling_bf16": "thinkingmachines_Inkling-2-Mini",
        "inkling_base_bf16": "thinkingmachines_Inkling-2-Mini-Base",
    }
    for tag in m["checkpoints"]:
        rows = []
        for pi in m["prompts"]:
            for r in m["radii"]:
                for R in m["R_values"]:
                    for mode in m["modes"]:
                        out = f"{RUNS}/{tag}/p0/match/r{fmt(r)}/R{R}/p{pi}/{mode}"
                        rows.append(base_job(tag, mode, out, r=r, R=R, steps=m["steps"],
                                             dirs=m["dirs"], prompt_index=pi,
                                             save_states=True, no_lp=False))
        write_jsonl(HERE / f"match_{tag}.jsonl", rows)


if __name__ == "__main__":
    main()
