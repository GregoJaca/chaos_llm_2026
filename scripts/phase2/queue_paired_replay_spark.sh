#!/bin/bash
# Exactly paired matched replay for the four large models at r_cal:
# same 128 directions (seed 7101, K=128) as the rsweep closed-loop run.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/grego/LLM/venv5/bin/python
declare -A MODEL DT LL R
MODEL[ds14]=/home/grego/LLM/models/DeepSeek-R1-Distill-Qwen-14B; DT[ds14]=float16; LL[ds14]=12,24,36,47; R[ds14]=0.005
MODEL[qwen314]=/home/grego/LLM/models/Qwen3-14B;                 DT[qwen314]=float16; LL[qwen314]=10,20,30,39; R[qwen314]=0.3
MODEL[qwen35_9b]=/home/grego/LLM/models/Qwen3.5-9B;              DT[qwen35_9b]=float16; LL[qwen35_9b]=8,16,24,31; R[qwen35_9b]=0.5
MODEL[phi4]=/home/grego/LLM/models/phi-4;                        DT[phi4]=float16; LL[phi4]=10,20,30,39; R[phi4]=2.0
OUT=results/phase2
_p1=$(sed -n '1p' prompts.txt); PROMPT1=${_p1#*$'\t'}
echo "=== PAIRED REPLAY START $(date) ==="
for tag in ds14 qwen314 qwen35_9b phi4; do
  A="results/rsweep/$tag/p1/m1/T1.0/loop/k1/softloop.npz"
  out="$OUT/$tag/p1/rsweep/m1/T1.0/replay_loop/k1"
  [ -f "$A" ] || { echo "no loop $tag"; continue; }
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; continue; }
  echo "=== paired replay $tag $(date +%F' '%T) ==="
  timeout 21600 $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
    --steps 1600 --dirs 128 --r "${R[$tag]}" --save-layers "${LL[$tag]}" \
    --dtype "${DT[$tag]}" --window 4096 --seed 7101 --prompt "$PROMPT1" \
    --direction-mode dense --temp 1.0 --mode replay --replay-file "$A" --out "$out" \
    && echo "ok $out $(date +%F' '%T)" || echo "FAILED $out $(date +%F' '%T)"
done
echo "=== PAIRED REPLAY DONE $(date) ==="
