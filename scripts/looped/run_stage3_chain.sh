#!/bin/bash
# Stage 3: LOOP feedback-temperature sweep after stage 2.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS=/home/grego/LLM/models
RUNS=/home/grego/LLM/looped_runs
OLD=/home/grego/pyold.sh
LOG=$RUNS/stage3_chain.log
: > "$LOG"
while ! grep -q 'STAGE2 CHAIN ALL DONE' "$RUNS/stage2_chain.log" 2>/dev/null; do sleep 30; done
run_temp() {
  tag=$1; model=$2; family=$3
  echo "=== $tag TEMP START $(date) ===" >> "$LOG"
  $OLD -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype float32 \
      --queue scripts/looped/temp_${tag}.jsonl >> "$LOG" 2>&1
  echo "=== $tag TEMP DONE $(date) ===" >> "$LOG"
}
run_temp ouro14_fp32 ByteDance_Ouro-1.4B ouro
run_temp ouro26_fp32 ByteDance_Ouro-2.6B ouro
run_temp huginn_fp32 tomg-group-umd_huginn-0125 huginn
echo "=== STAGE3 CHAIN ALL DONE $(date) ===" >> "$LOG"
