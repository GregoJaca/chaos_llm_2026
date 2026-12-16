#!/bin/bash
# Radius calibration sweep for Huginn (bf16), prompt 0, R=4, K=8 dirs.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
MODEL=/home/grego/LLM/models/tomg-group-umd_huginn-0125
OUT=/home/grego/LLM/looped_runs/huginn_bf16/p0/sweep
STEPS=${STEPS:-200}
K=${K:-8}
for r in 0.3 1.0 3.0 10.0 30.0 100.0; do
  for mode in ar loop; do
    d=$OUT/$mode/r$r
    if [ -f "$d/softloop.npz" ]; then echo "skip $d"; continue; fi
    echo "=== $mode r=$r $(date +%T) ==="
    ~/pyold.sh -m chaos_llm.looped.generate --model $MODEL --family huginn --dtype=bfloat16 \
      --R 4 --prompt @prompts_long2.txt --prompt-index 0 --steps $STEPS --dirs $K \
      --r $r --seed 7101 --mode $mode --temp 1.0 --no-lp --out $d 2>&1 | tail -4
  done
done
echo "=== HUGINN CALIB DONE $(date) ==="
