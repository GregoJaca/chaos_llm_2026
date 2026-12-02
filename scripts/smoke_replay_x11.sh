#!/bin/bash
# Smoke test: AR run records e_ref; replay from that npz must be a proper null
# control (identical inputs for all rows -> token flips only from ties).
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
M=~/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B
A=results/smoke/ar
R=results/smoke/replay
rm -rf $A $R
python3 -m chaos_llm.run_softloop --model "$M" --steps 60 --temp 1.0 --dirs 10 \
  --r 0.2 --feedback argmax --save-layers 7,14,21,27 --dtype float32 --window 4096 \
  --seed 7001 --prompt @prompts.txt --direction-mode dense --out $A || exit 1
python3 -m chaos_llm.run_softloop --model "$M" --steps 60 --temp 1.0 --dirs 10 \
  --r 0.2 --save-layers 7,14,21,27 --dtype float32 --window 4096 \
  --seed 7001 --prompt @prompts.txt --direction-mode dense --out $R \
  --mode replay --replay-file $A/softloop.npz || exit 1
python3 - <<'PY'
import numpy as np
a = np.load("results/smoke/ar/softloop.npz")
r = np.load("results/smoke/replay/softloop.npz")
print("ar e_ref nonzero:", np.abs(a["e_ref"]).sum() > 0)
print("ar flips total:", int(a["flips"].sum()), "rows diverged:",
      int(((a["top1_rows"][1:] != a["top1_rows"][0]).any(1)).sum()))
print("replay flips total:", int(r["flips"].sum()),
      "max |dh|:", float(r["dh"].max()))
print("replay e_ref == ar e_ref:", np.allclose(a["e_ref"], r["e_ref"]))
PY
