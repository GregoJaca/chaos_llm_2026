#!/bin/bash
# Re-run the qwen3-4B AR/loop/replay panel with 16-direction chunks.  The
# original 24-direction chunks OOM'd at 1600 tokens on the 15 GB card; only the
# final 8-direction chunk (k6) survived and is removed here first.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/LLM/venv_tf/bin/python
MODEL=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507
R=0.03
K=16
STEPS=1600
DIRS=128
LL=9,18,27,35

rm -rf results/long2/qwen34/p1/T0/argmax/k6 results/long2/qwen34/p1/T1.0/loop/k6
mkdir -p results/long2/qwen34/p1/T0/argmax results/long2/qwen34/p1/T1.0/loop results/long2/qwen34/p1/T1.0/replay

sl () { # out K seed extra...
  local out=$1 k=$2 seed=$3; shift 3
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return; }
  echo "=== qwen34 $(basename $(dirname $out))/$(basename $out) K=$k r=$R $(date) ==="
  $PY -m chaos_llm.run_softloop --model "$MODEL" \
    --steps $STEPS --dirs $k --r $R --save-layers "$LL" \
    --dtype float16 --window 4096 --seed $seed --prompt @prompts.txt \
    --direction-mode dense --out "$out" "$@" || echo "FAILED $out"
}

for c in $(seq 1 8); do
  sl "results/long2/qwen34/p1/T0/argmax/k$c" $K $((7000+c)) --temp 1.0 --feedback argmax
done
for c in $(seq 1 8); do
  sl "results/long2/qwen34/p1/T1.0/loop/k$c" $K $((7000+c)) --temp 1.0 --feedback soft
done
for c in $(seq 1 4); do
  A=results/long2/qwen34/p1/T0/argmax/k$c
  [ -f "$A/softloop.npz" ] || { echo "no AR for replay k$c"; continue; }
  sl "results/long2/qwen34/p1/T1.0/replay/k$c" $K $((7000+c)) \
    --temp 1.0 --mode replay --replay-file "$A/softloop.npz"
done
echo "=== QWEN34 RERUN DONE $(date) ==="
