#!/bin/bash
# Follow-up for the jobs that crashed during the first phase-2 pass on spark.
#
# 1. long-horizon (3000 steps) for DeepSeek-14B: the 128-direction run OOMed on
#    the unified-memory device, so rerun in 32-direction chunks (4 loop chunks +
#    2 matched replay chunks).
# 2. the missing teacher-forced cells for the two hybrid models (Qwen3.5-9B,
#    Qwen3-14B) at prompts 2-7.  run_a1 aborts on its `r=0 duplicate rows differ`
#    determinism assertion for these models, so use run_softloop in replay mode
#    on the AR reference orbit: that is a strict teacher-forced control (fixed
#    token embeddings fed to every row) with the same directions and r.
#
# Run only after the main phase-2 queue has exited.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY=/home/grego/LLM/venv5/bin/python

STEPS=3000
STEPS_STD=1600
WINDOW=4096
OUT=results/phase2
PROMPT1=$(sed -n '1p' prompts.txt); PROMPT1=${PROMPT1#*$'\t'}
PROMPTS=prompts_long2.txt

get_prompt () {
  local k=$1 line
  if [ "$k" -eq 1 ]; then printf '%s' "$PROMPT1"
  else line=$(sed -n "$((k-1))p" "$PROMPTS"); printf '%s' "${line#*$'\t'}"; fi
}

run_soft () { # tag out steps K seed r prompt extra...
  local tag=$1 out=$2 steps=$3 K=$4 seed=$5 r=$6 ptxt=$7; shift 7
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  local model dtype layers try
  case "$tag" in
    ds14)      model=/home/grego/LLM/models/DeepSeek-R1-Distill-Qwen-14B; dtype=float16; layers=12,24,36,47 ;;
    qwen314)   model=/home/grego/LLM/models/Qwen3-14B;                 dtype=float16; layers=10,20,30,39 ;;
    qwen35_9b) model=/home/grego/LLM/models/Qwen3.5-9B;                dtype=float16; layers=8,16,24,31 ;;
    *) echo "unknown tag $tag"; return 1 ;;
  esac
  for try in 1 2; do
    echo "=== followup $tag $out steps=$steps K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    timeout 30000 $PY -m chaos_llm.run_softloop --model "$model" \
      --steps "$steps" --dirs "$K" --r "$r" --save-layers "$layers" \
      --dtype "$dtype" --window $WINDOW --seed "$seed" --prompt "$ptxt" \
      --direction-mode dense --out "$out" "$@" \
      && { echo "ok $out $(date +%F' '%T)"; return 0; }
    echo "FAILED $out (try $try) $(date +%F' '%T)"
    [ -f "$out/softloop.npz" ] && return 0
    sleep 20
  done
  return 1
}

echo "=== FOLLOWUP SPARK START $(date) ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true

# --- 1. DeepSeek-14B long horizon, 32 directions per chunk ---
tag=ds14; r=0.005
for c in 1 2 3 4; do
  run_soft "$tag" "$OUT/$tag/p1/long3000/T1.0/loop/k$c" $STEPS 32 $((7100+c)) "$r" "$PROMPT1" \
    --temp 1.0 --feedback soft
done
for c in 1 2; do
  L="$OUT/$tag/p1/long3000/T1.0/loop/k$c/softloop.npz"
  [ -f "$L" ] || continue
  run_soft "$tag" "$OUT/$tag/p1/long3000/T1.0/replay_loop/k$c" $STEPS 32 $((7100+c)) "$r" "$PROMPT1" \
    --temp 1.0 --mode replay --replay-file "$L"
done
echo "--- ds14 long3000 done $(date +%F' '%T) ---"

# --- 2. teacher-forced replacement for the hybrid models, prompts 2-7 ---
for tag in qwen35_9b qwen314; do
  case "$tag" in qwen35_9b) r=0.5 ;; qwen314) r=0.3 ;; esac
  for p in 2 3 4 5 6 7; do
    PTXT=$(get_prompt "$p")
    A="$OUT/$tag/p$p/T0/argmax/k1/softloop.npz"
    [ -f "$A" ] || { echo "no AR $tag p$p"; continue; }
    run_soft "$tag" "$OUT/$tag/p$p/T1.0/replay_ar/k1" $STEPS_STD 64 7101 "$r" "$PTXT" \
      --temp 1.0 --mode replay --replay-file "$A"
  done
  echo "--- $tag p2-p7 replay_ar done $(date +%F' '%T) ---"
done

echo "=== FOLLOWUP SPARK DONE $(date) ==="
