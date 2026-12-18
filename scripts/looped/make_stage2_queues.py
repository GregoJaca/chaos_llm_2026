"""Generate stage-2 radius x loop-count and multi-prompt queues."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "stage2_config.json").read_text(encoding="utf-8"))
RUNS = "/home/grego/LLM/looped_runs"


def fmt(x):
    return f"{float(x):g}"


def job(mode, out, r, R, pi, steps, dirs, states):
    return dict(mode=mode, prompt="@prompts_long2.txt", prompt_index=pi,
                steps=steps, dirs=dirs, R=R, r=float(r), seed=CFG["seed"], temp=CFG["temp"],
                no_lp=not states, save_states=states, out=out)


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(path.name, len(rows))


def main():
    for tag, c in CFG["rR"].items():
        rows = []
        for r in c["radii"]:
            for R in c["R_values"]:
                for mode in ("ar", "loop"):
                    out = f"{RUNS}/{tag}/p0/rR/r{fmt(r)}/R{R}/{mode}"
                    rows.append(job(mode, out, r, R, 0, 400, 16, True))
        write(HERE / f"rR_{tag}.jsonl", rows)
    for tag, c in CFG["multiprompt"].items():
        rows = []
        for pi in CFG["multiprompt_prompts"]:
            for r in c["radii"]:
                for mode in ("ar", "loop"):
                    out = f"{RUNS}/{tag}/p0/mp/r{fmt(r)}/p{pi}/{mode}"
                    rows.append(job(mode, out, r, c["R"], pi, CFG["steps"], CFG["dirs"], False))
        write(HERE / f"mp_{tag}.jsonl", rows)


if __name__ == "__main__":
    main()
