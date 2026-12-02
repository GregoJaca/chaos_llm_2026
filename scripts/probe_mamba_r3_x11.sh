#!/bin/bash
# mamba at r=6 already flips the very first token for some directions; test a
# milder r so onsets stay > 0 while keeping a useful divergence fraction.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY0=python3
MODEL=~/LLM/models--state-spaces--mamba-130m-hf
STEPS=600
DIRS=16
OUT=results/pilot2s
mkdir -p $OUT

run () {
  local r=$1
  local D=$OUT/mamba_dense_r$(echo $r | tr -d '.')
  [ -f "$D/softloop.npz" ] && { echo "skip $D"; return; }
  echo "=== mamba dense r=$r dirs=$DIRS steps=$STEPS $(date) ==="
  $PY0 -m chaos_llm.run_softloop --model "$MODEL" \
    --steps $STEPS --temp 1.0 --dirs $DIRS --r $r --feedback argmax \
    --save-layers 6,12,18,23 --dtype float32 --window 4096 \
    --seed 9105 --prompt @prompts.txt --direction-mode dense --out "$D" \
    || echo "FAILED $D"
}

run 3.0
echo "=== MAMBA R3 DONE $(date) ==="
