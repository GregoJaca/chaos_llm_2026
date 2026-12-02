#!/bin/bash
# long2 campaign (spark): same protocol as x11 for the four large models.
#   AR (argmax) / closed soft loop T=1 / TF / replay of the AR trajectory
# 128 directions x 1600 tokens, one chunk (the GB10 has memory for it).
# Per-model r comes from results/long2_r.txt:  <tag> <r> <kchunk>
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/grego/LLM/venv5/bin/python

declare -A MODEL DT LL
MODEL[ds14]=/home/grego/LLM/models/DeepSeek-R1-Distill-Qwen-14B; DT[ds14]=float16; LL[ds14]=12,24,36,47
MODEL[qwen314]=/home/grego/LLM/models/Qwen3-14B;                 DT[qwen314]=float16; LL[qwen314]=10,20,30,39
MODEL[qwen35_9b]=/home/grego/LLM/models/Qwen3.5-9B;              DT[qwen35_9b]=float16; LL[qwen35_9b]=8,16,24,31
MODEL[phi4]=/home/grego/LLM/models/phi-4;                        DT[phi4]=float16; LL[phi4]=10,20,30,39

STEPS=1600
DIRS=128
CONF=results/long2_r.txt
PROMPT=@prompts.txt

sl () { # tag out K seed extra_args...
  local tag=$1 out=$2 K=$3 seed=$4; shift 4
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return; }
  echo "=== $tag $(basename $(dirname $out))/$(basename $out) K=$K r=${R[$tag]} $(date) ==="
  $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
    --steps $STEPS --dirs $K --r "${R[$tag]}" --save-layers "${LL[$tag]}" \
    --dtype "${DT[$tag]}" --window 4096 --seed $seed --prompt $PROMPT \
    --direction-mode dense --out "$out" "$@" || echo "FAILED $out"
}

declare -A R KC
ORDER=""
while read -r tag r kc; do
  case "$tag" in ""|\#*) continue;; esac
  case " ds14 qwen314 qwen35_9b phi4 " in *" $tag "*) ;; *) continue;; esac
  R[$tag]=$r; KC[$tag]=${kc:-$DIRS}; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== LONG2 SPARK START $(date) models:$ORDER ==="

slchunks () { # tag mode dirname extra...
  local tag=$1 mode=$2 dn=$3; shift 3
  local K=${KC[$tag]}
  local N=$(( (DIRS + K - 1) / K ))
  for c in $(seq 1 $N); do
    local k=$(( K < DIRS - (c-1)*K ? K : DIRS - (c-1)*K ))
    sl "$tag" "results/long2/$tag/p1/$dn/k$c" $k $((7000+c)) "$@"
  done
}

for tag in $ORDER; do
  slchunks "$tag" argmax T0/argmax --temp 1.0 --feedback argmax
done
for tag in $ORDER; do
  slchunks "$tag" loop T1.0/loop --temp 1.0 --feedback soft
done
for tag in $ORDER; do
  D=results/long2/$tag/p1/TF
  [ -f "$D/a1.npz" ] && { echo "skip tf $tag"; continue; }
  echo "=== tf $tag r=${R[$tag]} $(date) ==="
  $PY -m chaos_llm.run_a1 --model "${MODEL[$tag]}" \
    --dtype "${DT[$tag]}" --prompt "$PROMPT" --window 4096 \
    --max-new-tokens "$STEPS" --num-directions "$DIRS" --radii "${R[$tag]}" \
    --layers "${LL[$tag]}" --dense --batch-dirs 2 \
    --seed 7000 --out "$D" || echo "FAILED tf $tag"
done
for tag in $ORDER; do
  K=${KC[$tag]}; N=$(( (64 + K - 1) / K ))
  for c in $(seq 1 $N); do
    k=$(( K < 64 - (c-1)*K ? K : 64 - (c-1)*K ))
    A=results/long2/$tag/p1/T0/argmax/k$c
    [ -f "$A/softloop.npz" ] || { echo "no AR for replay $tag k$c"; continue; }
    sl "$tag" "results/long2/$tag/p1/T1.0/replay/k$c" $k $((7000+c)) \
      --temp 1.0 --mode replay --replay-file "$A/softloop.npz"
  done
done
echo "=== LONG2 SPARK DONE $(date) ==="
