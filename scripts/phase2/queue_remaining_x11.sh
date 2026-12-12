#!/bin/bash
# Remaining x11 work:
#   A. rotation angles for the six models that failed (fixed compat script)
#   B. T=0.5 loop + matched replay for Qwen3-4B and Phi-4-mini
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python

declare -A MODEL PYV DT LL
MODEL[qwen25]=~/LLM/models--Qwen--Qwen2.5-3B-Instruct;    PYV[qwen25]=$PY;    DT[qwen25]=float16; LL[qwen25]=9,18,27,35
MODEL[qwen34]=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507; PYV[qwen34]=$PY;    DT[qwen34]=float16; LL[qwen34]=9,18,27,35
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;             PYV[qwen35]=$PY311; DT[qwen35]=float32; LL[qwen35]=6,12,18,23
MODEL[phi]=~/LLM/models--microsoft--Phi-4-mini-instruct;  PYV[phi]=$PY;       DT[phi]=float16; LL[phi]=8,16,24,31
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;   PYV[mamba]=$PY0;    DT[mamba]=float32; LL[mamba]=6,12,18,23
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;      PYV[pythia]=$PY0;   DT[pythia]=float32; LL[pythia]=6,12,18,23
KC_qwen34=16; KC_qwen35=64; KC_phi=16
WINDOW=4096
OUT=results/phase2
_p1=$(sed -n '1p' prompts.txt); PROMPT1=${_p1#*$'\t'}
declare -A R
R[qwen34]=0.03; R[qwen35]=0.10; R[phi]=0.02
nch () { echo $(( ($1 + $2 - 1) / $2 )); }
ck () { local K=$1 nd=$2 c=$3; local left=$(( nd - (c-1)*K )); [ "$left" -lt "$K" ] && echo "$left" || echo "$K"; }

run_soft () {
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  local try
  for try in 1 2; do
    echo "=== rem $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    timeout 21600 ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps 1600 --dirs $K --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window $WINDOW --seed $seed --prompt "$ptxt" \
      --direction-mode dense --out "$out" "$@" \
      && { echo "ok $out $(date +%F' '%T)"; return 0; }
    echo "FAILED $out (try $try) $(date +%F' '%T)"
    [ -f "$out/softloop.npz" ] && return 0
    sleep 20
  done
  return 1
}

echo "=== REMAINING X11 START $(date) ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

# A. rotation angles
for tag in qwen25 qwen34 qwen35 phi mamba pythia; do
  out="results/nonnorm/${tag}_w4096"
  [ -f "$out/nonnorm.npz" ] && { echo "skip $out"; continue; }
  echo "=== nonnorm $tag $(date +%F' '%T) ==="
  timeout 21600 ${PYV[$tag]} scripts/phase2/run_nonnorm_compat.py --model "${MODEL[$tag]}" \
    --run "results/long2/$tag/p1/TF" --tokens 16,50,123,143,200 --out "$out" \
    && echo "ok $out $(date +%F' '%T)" || echo "FAILED $out $(date +%F' '%T)"
done
echo "--- A nonnorm done $(date +%F' '%T) ---"

# B. T=0.5
for tag in qwen34 phi; do
  K=$(eval echo \$KC_$tag); r=${R[$tag]}
  for c in $(seq 1 $(nch 64 $K)); do
    k=$(ck $K 64 $c)
    run_soft "$tag" "$OUT/$tag/p1/T0.5/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 0.5 --feedback soft
  done
  for c in $(seq 1 $(nch 32 $K)); do
    k=$(ck $K 32 $c)
    L="$OUT/$tag/p1/T0.5/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/T0.5/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 0.5 --mode replay --replay-file "$L"
  done
done
echo "--- B T=0.5 done $(date +%F' '%T) ---"

echo "=== REMAINING X11 DONE $(date) ==="
