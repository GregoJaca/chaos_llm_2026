#!/bin/bash
# Expanded campaign: fine radius sweeps and matched Inkling trained/Base grids.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS=/home/grego/LLM/models
RUNS=/home/grego/LLM/looped_runs
VENV=/home/grego/LLM/venv/bin/python
OLD=/home/grego/pyold.sh
LOG=$RUNS/expanded_chain.log
: > "$LOG"

run_fine() {
  tag=$1; model=$2; family=$3; dtype=$4; py=$5
  echo "=== $tag FINE SMOKE START $(date) ===" >> "$LOG"
  $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
      --queue scripts/looped/fine_smoke_${tag}.jsonl >> "$LOG" 2>&1
  echo "=== $tag FINE SMOKE DONE $(date) ===" >> "$LOG"
  if [ -f "$RUNS/$tag/fine_smoke/ar/softloop.npz" ] && [ -f "$RUNS/$tag/fine_smoke/loop/softloop.npz" ]; then
    if [ -f "scripts/looped/ultrafine_${tag}.jsonl" ]; then
      echo "=== $tag ULTRAFINE START $(date) ===" >> "$LOG"
      $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
          --queue scripts/looped/ultrafine_${tag}.jsonl >> "$LOG" 2>&1
      echo "=== $tag ULTRAFINE DONE $(date) ===" >> "$LOG"
    fi
    echo "=== $tag FINE START $(date) ===" >> "$LOG"
    $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
        --queue scripts/looped/fine_${tag}.jsonl >> "$LOG" 2>&1
    echo "=== $tag FINE DONE $(date) ===" >> "$LOG"
  else
    echo "=== $tag FINE SKIPPED (smoke failed) $(date) ===" >> "$LOG"
  fi
}

run_match() {
  tag=$1; model=$2
  echo "=== $tag MATCH START $(date) ===" >> "$LOG"
  $VENV -m chaos_llm.looped.worker --model $MODELS/$model --family inkling --dtype bfloat16 \
      --queue scripts/looped/match_${tag}.jsonl >> "$LOG" 2>&1
  echo "=== $tag MATCH DONE $(date) ===" >> "$LOG"
}

run_fine ouro14_fp32 ByteDance_Ouro-1.4B ouro float32 "$OLD"
run_fine ouro26_fp32 ByteDance_Ouro-2.6B ouro float32 "$OLD"
run_fine huginn_fp32 tomg-group-umd_huginn-0125 huginn float32 "$OLD"
run_fine sensenova_fp32 sensenova_SenseNova-Loop-9B sensenova float32 "$VENV"
run_fine inkling_fp32 thinkingmachines_Inkling-2-Mini inkling float32 "$VENV"
run_fine inkling_base_fp32 thinkingmachines_Inkling-2-Mini-Base inkling float32 "$VENV"
run_match inkling_bf16 thinkingmachines_Inkling-2-Mini
run_match inkling_base_bf16 thinkingmachines_Inkling-2-Mini-Base
echo "=== EXPANDED CHAIN ALL DONE $(date) ===" >> "$LOG"
