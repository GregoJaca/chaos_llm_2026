#!/bin/bash
# Extra high-value runs for the free GPU time (spark), after the first
# follow-up finished.
#
#   A. AR-orbit replay at m1 (the four-mode matrix at the calibrated radius)
#   B. independent sampling loop (sample_ind) + matched replay
#   C. 512 AR directions for Phi-4 (its divergence fraction is censored at 128)
#
# Every job is skipped when its npz exists, so rerunning after a crash loses nothing.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY=/home/grego/LLM/venv5/bin/python

declare -A MODEL DT LL
MODEL[ds14]=/home/grego/LLM/models/DeepSeek-R1-Distill-Qwen-14B; DT[ds14]=float16; LL[ds14]=12,24,36,47
MODEL[qwen314]=/home/grego/LLM/models/Qwen3-14B;                 DT[qwen314]=float16; LL[qwen314]=10,20,30,39
MODEL[qwen35_9b]=/home/grego/LLM/models/Qwen3.5-9B;              DT[qwen35_9b]=float16; LL[qwen35_9b]=8,16,24,31
MODEL[phi4]=/home/grego/LLM/models/phi-4;                        DT[phi4]=float16; LL[phi4]=10,20,30,39

STEPS=1600
WINDOW=4096
ND=128
ND_REP=64
OUT=results/phase2
CONF=results/rsweep_r.txt
_p1=$(sed -n '1p' prompts.txt); PROMPT1=${_p1#*$'\t'}

declare -A R KC
ORDER=""
while read -r tag r kc nd; do
  case "$tag" in ""|\#*) continue;; esac
  [ -n "${MODEL[$tag]:-}" ] || continue
  R[$tag]=$r; KC[$tag]=${kc:-128}; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== EXTRA SPARK START $(date) models:$ORDER ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true

run_soft () { # tag out K seed r prompt extra...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  local try
  for try in 1 2; do
    echo "=== extra $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    timeout 21600 $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps $STEPS --dirs $K --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window $WINDOW --seed $seed --prompt "$ptxt" \
      --direction-mode dense --out "$out" "$@" \
      && { echo "ok $out $(date +%F' '%T)"; return 0; }
    echo "FAILED $out (try $try) $(date +%F' '%T)"
    [ -f "$out/softloop.npz" ] && return 0
    sleep 20
  done
  return 1
}

# ---- A. AR-orbit replay at m1 ----------------------------------------------
for tag in $ORDER; do
  A="results/rsweep/$tag/p1/m1/T0/argmax/k1/softloop.npz"
  [ -f "$A" ] || { echo "no rsweep AR $tag m1"; continue; }
  run_soft "$tag" "$OUT/$tag/p1/rsweep/m1/T1.0/replay_ar/k1" $ND_REP 7101 "${R[$tag]}" "$PROMPT1" --temp 1.0 --mode replay --replay-file "$A"
done
echo "--- A m1 AR replay done $(date +%F' '%T) ---"

# ---- B. independent sampling loop + matched replay -------------------------
for tag in $ORDER; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in $(seq 1 $(( (ND + K - 1) / K ))); do
    k=$K; left=$(( ND - (c-1)*K )); [ "$left" -lt "$K" ] && k=$left
    run_soft "$tag" "$OUT/$tag/p1/T1.0/sample_ind/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback sample_ind --sample-seed 7
  done
  for c in $(seq 1 $(( (ND_REP + K - 1) / K ))); do
    k=$K; left=$(( ND_REP - (c-1)*K )); [ "$left" -lt "$K" ] && k=$left
    L="$OUT/$tag/p1/T1.0/sample_ind/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/T1.0/replay_sample/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- B sample_ind done $(date +%F' '%T) ---"

# ---- C. 512 AR directions for Phi-4 ----------------------------------------
tag=phi4; K=${KC[$tag]}; r=${R[$tag]}
for c in 1 2 3 4; do
  run_soft "$tag" "$OUT/$tag/p1/k512/T0/argmax/k$c" $K $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback argmax
done
echo "--- C k512 phi4 done $(date +%F' '%T) ---"

echo "=== EXTRA SPARK DONE $(date) ==="
