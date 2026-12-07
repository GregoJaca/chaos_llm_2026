#!/bin/bash
# Extra high-value runs for the free GPU time (x11).
#
#   A. closed-loop + matched replay at r=2 r_cal (the missing m2 rung)
#   B. T=0.5 loop + matched replay (completes the temperature sweep for the T4 models)
#   C. independent sampling loop (sample_ind) + matched replay: the discrete-sampling
#      counterpart of the mean loop, which the CRN runs cannot show (CRN shares one
#      sampled token across rows, so it is teacher forced by construction)
#   D. matched replay for prompts 2-4 of the two fast models that lack it
#
# Every job is skipped when its npz exists, so rerunning after a crash loses nothing.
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
MODEL[qwen34]=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507;            PYV[qwen34]=$PY;    DT[qwen34]=float16; LL[qwen34]=9,18,27,35
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;                        PYV[qwen35]=$PY311; DT[qwen35]=float32; LL[qwen35]=6,12,18,23
MODEL[phi]=~/LLM/models--microsoft--Phi-4-mini-instruct;             PYV[phi]=$PY;       DT[phi]=float16; LL[phi]=8,16,24,31
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;              PYV[mamba]=$PY0;    DT[mamba]=float32; LL[mamba]=6,12,18,23
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;                 PYV[pythia]=$PY0;   DT[pythia]=float32; LL[pythia]=6,12,18,23
MODEL[randqwen]=~/LLM/models--randqwen-g1.0;                         PYV[randqwen]=$PY0; DT[randqwen]=float32; LL[randqwen]=7,14,21,27

STEPS=1600
WINDOW=4096
ND=128
ND_REP=64
OUT=results/phase2
CONF=results/rsweep_r.txt
_p1=$(sed -n '1p' prompts.txt); PROMPT1=${_p1#*$'\t'}
PROMPTS=prompts_long2.txt

get_prompt () {
  local k=$1 line
  if [ "$k" -eq 1 ]; then printf '%s' "$PROMPT1"
  else line=$(sed -n "$((k-1))p" "$PROMPTS"); printf '%s' "${line#*$'\t'}"; fi
}
nch () { echo $(( ($1 + $2 - 1) / $2 )); }
mult_r () { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.10g", a*b}'; }
ck () { local K=$1 nd=$2 c=$3; local left=$(( nd - (c-1)*K )); [ "$left" -lt "$K" ] && echo "$left" || echo "$K"; }

declare -A R KC
ORDER=""
while read -r tag r kc nd; do
  case "$tag" in ""|\#*) continue;; esac
  [ -n "${MODEL[$tag]:-}" ] || continue
  R[$tag]=$r; KC[$tag]=$kc; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== EXTRA X11 START $(date) models:$ORDER ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

run_soft () { # tag out K seed r prompt extra...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  local try
  for try in 1 2; do
    echo "=== extra $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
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

# ---- A. m2 loop + matched replay -------------------------------------------
for tag in ds15 qwen25 qwen35 randqwen mamba pythia; do
  K=${KC[$tag]}; r=$(mult_r "${R[$tag]}" 2)
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m2/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback soft
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/rsweep/m2/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m2/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- A m2 done $(date +%F' '%T) ---"

# ---- B. T=0.5 loop + matched replay ----------------------------------------
for tag in ds15 qwen25 randqwen mamba; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/T0.5/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 0.5 --feedback soft
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/T0.5/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/T0.5/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 0.5 --mode replay --replay-file "$L"
  done
done
echo "--- B T=0.5 done $(date +%F' '%T) ---"

# ---- C. independent sampling loop + matched replay -------------------------
for tag in ds15 randqwen; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/T1.0/sample_ind/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback sample_ind --sample-seed 7
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/T1.0/sample_ind/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/T1.0/replay_sample/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- C sample_ind done $(date +%F' '%T) ---"

# ---- D. matched replay, prompts 2-4, fast models ---------------------------
for p in 2 3 4; do
  PTXT=$(get_prompt "$p")
  for tag in qwen35 pythia; do
    K=${KC[$tag]}; r=${R[$tag]}
    for c in $(seq 1 $(nch $ND_REP $K)); do
      k=$(ck $K $ND_REP $c)
      L="$OUT/$tag/p$p/T1.0/loop/k$c/softloop.npz"
      [ -f "$L" ] || continue
      run_soft "$tag" "$OUT/$tag/p$p/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PTXT" --temp 1.0 --mode replay --replay-file "$L"
    done
  done
done
echo "--- D prompt replays done $(date +%F' '%T) ---"

echo "=== EXTRA X11 DONE $(date) ==="
