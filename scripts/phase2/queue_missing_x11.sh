#!/bin/bash
# Missing data for the paper, x11 part (8 small/medium models).
#
#   A. rotation angles (run_nonnorm) for the models that never had them
#   B. CRN sampling control for Qwen3-4B, Phi-4-mini, Pythia-410m
#   C. T-sweep beyond T=1 (loop + matched replay) for the same four models
#
# Every job is skipped when its output exists, so reruns lose nothing.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python

declare -A MODEL PYV DT LL NL
MODEL[ds15]=~/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B; PYV[ds15]=$PY0;   DT[ds15]=float32; LL[ds15]=7,14,21,27;      NL[ds15]=28
MODEL[qwen25]=~/LLM/models--Qwen--Qwen2.5-3B-Instruct;               PYV[qwen25]=$PY;    DT[qwen25]=float16; LL[qwen25]=9,18,27,35; NL[qwen25]=36
MODEL[qwen34]=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507;            PYV[qwen34]=$PY;    DT[qwen34]=float16; LL[qwen34]=9,18,27,35; NL[qwen34]=36
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;                        PYV[qwen35]=$PY311; DT[qwen35]=float32; LL[qwen35]=6,12,18,23; NL[qwen35]=24
MODEL[phi]=~/LLM/models--microsoft--Phi-4-mini-instruct;             PYV[phi]=$PY;       DT[phi]=float16; LL[phi]=8,16,24,31;    NL[phi]=32
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;              PYV[mamba]=$PY0;    DT[mamba]=float32; LL[mamba]=6,12,18,23; NL[mamba]=24
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;                 PYV[pythia]=$PY0;   DT[pythia]=float32; LL[pythia]=6,12,18,23; NL[pythia]=24
MODEL[randqwen]=~/LLM/models--randqwen-g1.0;                         PYV[randqwen]=$PY0; DT[randqwen]=float32; LL[randqwen]=7,14,21,27; NL[randqwen]=28

STEPS=1600
WINDOW=4096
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
ck () { local K=$1 nd=$2 c=$3; local left=$(( nd - (c-1)*K )); [ "$left" -lt "$K" ] && echo "$left" || echo "$K"; }

run_soft () { # tag out K seed r prompt extra...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  local try
  for try in 1 2; do
    echo "=== miss $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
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

echo "=== MISSING X11 START $(date) ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

# ---------------------------------------------------------------------------
# A. rotation angles (non-normality) - uses the long2 teacher-forced a1 run
# ---------------------------------------------------------------------------
for tag in qwen25 qwen34 qwen35 phi pythia; do
  out="results/nonnorm/${tag}_w4096"
  [ -f "$out/nonnorm.npz" ] && { echo "skip $out"; continue; }
  L=${NL[$tag]}; q=$(( L / 4 )); h=$(( L / 2 )); t=$(( 3 * L / 4 )); last=$(( L - 1 ))
  echo "=== nonnorm $tag layers 0,$q,$h,$t,$last $(date +%F' '%T) ==="
  timeout 21600 ${PYV[$tag]} -m chaos_llm.run_nonnorm --model "${MODEL[$tag]}" \
    --run "results/long2/$tag/p1/TF" --tokens 16,50,123,143,200 \
    --layers "0,$q,$h,$t,$last" --full-layers "0,$h,$last" --out "$out" \
    && echo "ok $out $(date +%F' '%T)" || echo "FAILED $out $(date +%F' '%T)"
done
echo "--- A nonnorm done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# B. CRN sampling control
# ---------------------------------------------------------------------------
for tag in qwen34 phi pythia; do
  K=${KC[$tag]}; r=${R[$tag]}
  case $tag in pythia) ND=128;; *) ND=64;; esac
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/T1.0/crn/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 1.0 --feedback sample_crn --sample-seed 7
  done
done
echo "--- B CRN done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# C. temperature sweep (loop + matched replay)
# ---------------------------------------------------------------------------
for T in 0.35 2.0; do
  for tag in qwen34 qwen35 phi pythia; do
    K=${KC[$tag]}; r=${R[$tag]}
    case $tag in qwen35|pythia) ND=128; NDR=64;; *) ND=64; NDR=32;; esac
    for c in $(seq 1 $(nch $ND $K)); do
      k=$(ck $K $ND $c)
      run_soft "$tag" "$OUT/$tag/p1/T$T/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp $T --feedback soft
    done
    for c in $(seq 1 $(nch $NDR $K)); do
      k=$(ck $K $NDR $c)
      L="$OUT/$tag/p1/T$T/loop/k$c/softloop.npz"
      [ -f "$L" ] || continue
      run_soft "$tag" "$OUT/$tag/p1/T$T/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp $T --mode replay --replay-file "$L"
    done
  done
  echo "--- C T=$T done $(date +%F' '%T) ---"
done

# ---------------------------------------------------------------------------
# D. T=0.5 for the two fast models (completes the sweep)
# ---------------------------------------------------------------------------
for tag in qwen35 pythia; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in $(seq 1 $(nch 128 $K)); do
    k=$(ck $K 128 $c)
    run_soft "$tag" "$OUT/$tag/p1/T0.5/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 0.5 --feedback soft
  done
  for c in $(seq 1 $(nch 64 $K)); do
    k=$(ck $K 64 $c)
    L="$OUT/$tag/p1/T0.5/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/T0.5/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" --temp 0.5 --mode replay --replay-file "$L"
  done
done
echo "--- D T=0.5 done $(date +%F' '%T) ---"

echo "=== MISSING X11 DONE $(date) ==="
