#!/bin/bash
# Radius calibration sweep for Ouro-1.4B (FP32), prompt 0, R=4, K=16 dirs.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/home/grego/LLM/models/ByteDance_Ouro-1.4B
OUT=/home/grego/LLM/looped_runs/ouro14_fp32/p0/sweep
STEPS=${STEPS:-300}
K=${K:-16}
for r in 0.003 0.01 0.03 0.1 0.3 1.0; do
  for mode in ar loop; do
    d=$OUT/$mode/r$r
    if [ -f "$d/softloop.npz" ]; then echo "skip $d"; continue; fi
    echo "=== $mode r=$r $(date +%T) ==="
    ~/pyold.sh -m chaos_llm.looped.generate --model $MODEL --family ouro --dtype=float32 \
      --R 4 --prompt @prompts_long2.txt --prompt-index 0 --steps $STEPS --dirs $K \
      --r $r --seed 7101 --mode $mode --temp 1.0 --no-lp --out $d 2>&1 | tail -3
  done
done
echo "=== CALIB DONE $(date) ==="
