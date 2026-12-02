#!/bin/bash
# Follow-up to the r=3 Mamba probe: the prompt has a near-tie at the very first
# generated token (m_ref[0]=0.158 nats), so r=3 may still flip t=0.  Scan two
# smaller radii with enough directions/steps to decide whether a radius exists
# that diverges persistently but never at t=0.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY0=python3
MODEL=~/LLM/models--state-spaces--mamba-130m-hf
STEPS=800
DIRS=32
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

run 1.5
run 1.0
echo "=== MAMBA LOW-R DONE $(date) ==="
