#!/bin/bash
# Generate 128 directions of T=0 independent autoregressive (argmax) AND
# 128 directions of T=0 teacher-forced (run_a1) across the 4 big models on Spark.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/grego/LLM/venv5/bin/python

declare -A MODEL RL LL
MODEL[qwen314]=/home/grego/LLM/models/Qwen3-14B;                 RL[qwen314]=0.1; LL[qwen314]=10,20,30,39
MODEL[ds14]=/home/grego/LLM/models/DeepSeek-R1-Distill-Qwen-14B; RL[ds14]=0.1;    LL[ds14]=12,24,36,47
MODEL[phi4]=/home/grego/LLM/models/phi-4;                        RL[phi4]=0.1;    LL[phi4]=10,20,30,39
MODEL[qwen35_9b]=/home/grego/LLM/models/Qwen3.5-9B;              RL[qwen35_9b]=0.1; LL[qwen35_9b]=8,16,24,31

ORDER="qwen314 ds14 qwen35_9b phi4"
STEPS=800

echo "=== SPARK 128-DIR QUEUE START $(date) ==="

# 1. Teacher-forced T=0 (128 directions, 800 tokens, fp32)
for tag in $ORDER; do
  D=results/longtf_128/$tag
  [ -f "$D/a1.npz" ] && { echo "skip tf $D"; continue; }
  echo "=== tf128 $tag $(date) ==="
  $PY -m chaos_llm.run_a1 --model "${MODEL[$tag]}" --dtype float32 --prompt @prompts.txt \
    --window 4096 --max-new-tokens "$STEPS" --num-directions 128 --radii "${RL[$tag]}" \
    --layers "${LL[$tag]}" --batch-dirs 2 --out "$D" || echo "FAILED tf128 $tag"
done

# 2. Independent autoregressive T=0 (argmax, 2 x 64 = 128 directions, 800 steps)
for tag in $ORDER; do
  for c in 1 2; do
    D=results/longloop_argmax/$tag/T0/k$c
    [ -f "$D/softloop.npz" ] && { echo "skip argmax $D"; continue; }
    echo "=== argmax $tag k$c $(date) ==="
    $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" --steps "$STEPS" --temp 1.0 \
      --dirs 64 --r "${RL[$tag]}" --feedback argmax --save-layers "${LL[$tag]}" \
      --dtype float16 --window 4096 --seed $((9200+c)) --prompt @prompts.txt --out "$D" \
      || echo "FAILED argmax $D"
  done
done

echo "=== SPARK 128-DIR QUEUE DONE $(date) ==="
