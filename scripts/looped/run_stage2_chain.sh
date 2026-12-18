#!/bin/bash
# Stage 2 waits for the expanded chain, then fills radius x R and prompt replication.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS=/home/grego/LLM/models
RUNS=/home/grego/LLM/looped_runs
VENV=/home/grego/LLM/venv/bin/python
OLD=/home/grego/pyold.sh
LOG=$RUNS/stage2_chain.log
: > "$LOG"
while ! grep -q 'EXPANDED CHAIN ALL DONE' "$RUNS/expanded_chain.log" 2>/dev/null; do sleep 30; done

run_rR() {
  tag=$1; model=$2; family=$3; dtype=$4; py=$5
  echo "=== $tag rR START $(date) ===" >> "$LOG"
  $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
      --queue scripts/looped/rR_${tag}.jsonl >> "$LOG" 2>&1
  echo "=== $tag rR DONE $(date) ===" >> "$LOG"
}
run_mp() {
  tag=$1; model=$2; family=$3; dtype=$4; py=$5
  echo "=== $tag MP START $(date) ===" >> "$LOG"
  $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
      --queue scripts/looped/mp_${tag}.jsonl >> "$LOG" 2>&1
  echo "=== $tag MP DONE $(date) ===" >> "$LOG"
}

run_rR ouro14_fp32 ByteDance_Ouro-1.4B ouro float32 "$OLD"
run_rR ouro26_fp32 ByteDance_Ouro-2.6B ouro float32 "$OLD"
run_rR huginn_fp32 tomg-group-umd_huginn-0125 huginn float32 "$OLD"
run_mp ouro14_fp32 ByteDance_Ouro-1.4B ouro float32 "$OLD"
run_mp ouro26_fp32 ByteDance_Ouro-2.6B ouro float32 "$OLD"
run_mp huginn_fp32 tomg-group-umd_huginn-0125 huginn float32 "$OLD"
run_mp sensenova_fp32 sensenova_SenseNova-Loop-9B sensenova float32 "$VENV"
run_mp inkling_fp32 thinkingmachines_Inkling-2-Mini inkling float32 "$VENV"
run_mp inkling_base_fp32 thinkingmachines_Inkling-2-Mini-Base inkling float32 "$VENV"
echo "=== STAGE2 CHAIN ALL DONE $(date) ===" >> "$LOG"
