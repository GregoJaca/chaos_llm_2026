#!/bin/bash
# Lower-radius rung (m0.5, and m0.25 for DeepSeek-1.5B) for the models whose AR
# divergence at r_cal is too early (median onset < 100 tokens).  Same seeds and
# chunk sizes as the m1 runs, so the directions match the existing ladder and
# the comparison across r is paired.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python

declare -A MODEL PYV DT LL
MODEL[ds15]=~/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B; PYV[ds15]=$PY0;   DT[ds15]=float32; LL[ds15]=7,14,21,27
MODEL[qwen25]=~/LLM/models--Qwen--Qwen2.5-3B-Instruct;               PYV[qwen25]=$PY;    DT[qwen25]=float16; LL[qwen25]=9,18,27,35
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;                        PYV[qwen35]=$PY311; DT[qwen35]=float32; LL[qwen35]=6,12,18,23
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;              PYV[mamba]=$PY0;    DT[mamba]=float32; LL[mamba]=6,12,18,23
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;                 PYV[pythia]=$PY0;   DT[pythia]=float32; LL[pythia]=6,12,18,23
MODEL[randqwen]=~/LLM/models--randqwen-g1.0;                         PYV[randqwen]=$PY0; DT[randqwen]=float32; LL[randqwen]=7,14,21,27

STEPS=1600
WINDOW=4096
ND=128
OUT=results/phase2
CONF=results/rsweep_r.txt
_p1=$(sed -n '1p' prompts.txt); PROMPT1=${_p1#*$'\t'}

declare -A R KC
while read -r tag r kc nd; do
  case "$tag" in ""|\#*) continue;; esac
  [ -n "${MODEL[$tag]:-}" ] || continue
  R[$tag]=$r; KC[$tag]=$kc
done < "$CONF"

nch () { echo $(( ($1 + $2 - 1) / $2 )); }
mult_r () { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.10g", a*b}'; }
ck () { local K=$1 nd=$2 c=$3; local left=$(( nd - (c-1)*K )); [ "$left" -lt "$K" ] && echo "$left" || echo "$K"; }

run_soft () {
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  local try
  for try in 1 2; do
    echo "=== r05 $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    timeout 21600 ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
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

echo "=== R05 X11 START $(date) ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

for tag in ds15 randqwen mamba pythia; do
  K=${KC[$tag]}; r=$(mult_r "${R[$tag]}" 0.5)
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m0.5/T0/argmax/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback argmax
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m0.5/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback soft
  done
done
echo "--- m0.5 done $(date +%F' '%T) ---"

tag=ds15; K=${KC[$tag]}; r=$(mult_r "${R[$tag]}" 0.25)
for c in $(seq 1 $(nch $ND $K)); do
  k=$(ck $K $ND $c)
  run_soft "$tag" "$OUT/$tag/p1/rsweep/m0.25/T0/argmax/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback argmax
  run_soft "$tag" "$OUT/$tag/p1/rsweep/m0.25/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback soft
done
echo "--- m0.25 done $(date +%F' '%T) ---"

echo "=== R05 X11 DONE $(date) ==="
