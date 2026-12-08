#!/bin/bash
# Missing data for the paper, spark part (the four large models).
#
#   A. rotation angles for Qwen3.5-9B (run_nonnorm_big)
#   B. all-layer depth data for Qwen3.5-9B: a 300-token teacher-forced run with
#      every layer saved (run_a1 aborts on this hybrid model's determinism
#      assertion, run_softloop replay does not), then the big-model npz.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY=/home/grego/LLM/venv5/bin/python
MODEL=/home/grego/LLM/models/Qwen3.5-9B
OUT=results/phase2/qwen35_9b/p1/depth/T1.0/replay_ar

echo "=== MISSING SPARK START $(date) ==="

# A. rotation angles
if [ ! -f results/nonnorm/qwen35_9b_w4096/nonnorm.npz ]; then
  echo "=== nonnorm qwen35_9b $(date +%F' '%T) ==="
  timeout 21600 $PY -m chaos_llm.run_nonnorm_big --model $MODEL --dtype float16 \
    --run results/long2/qwen35_9b/p1/TF --tokens 16,50,123,143,200 \
    --layers 0,8,16,24,31 --full-layers 0,16,31 \
    --out results/nonnorm/qwen35_9b_w4096 \
    && echo "ok nonnorm $(date +%F' '%T)" || echo "FAILED nonnorm $(date +%F' '%T)"
else
  echo "skip nonnorm"
fi

# B. all-layer depth data
if [ ! -f "$OUT/softloop.npz" ]; then
  A=results/phase2/qwen35_9b/p1/T0/argmax/k1/softloop.npz
  if [ -f "$A" ]; then
    echo "=== depth qwen35_9b $(date +%F' '%T) ==="
    timeout 21600 $PY -m chaos_llm.run_softloop --model $MODEL --steps 300 \
      --dirs 128 --r 0.1 --save-layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 \
      --dtype float16 --window 4096 --seed 7101 --prompt @prompts.txt \
      --direction-mode dense --temp 1.0 --mode replay --replay-file "$A" --out "$OUT" \
      && echo "ok depth $(date +%F' '%T)" || echo "FAILED depth $(date +%F' '%T)"
  else
    echo "no AR reference for depth"
  fi
else
  echo "skip depth run"
fi
if [ -f "$OUT/softloop.npz" ] && [ ! -f results_big_small/big_Qwen3_5_9B_inter.npz ]; then
  $PY scripts/phase2/make_depth_big.py --run "$OUT" --tag inter --name Qwen3_5_9B || echo "FAILED extract"
fi

echo "=== MISSING SPARK DONE $(date) ==="
