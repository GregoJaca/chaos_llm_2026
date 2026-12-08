#!/bin/bash
# rsweep (x11): radius ladder for the 8 models that fit on the T4.
#   AR   : argmax feedback, dense Gaussian directions, multiplier {2,4,8,16}
#   loop : closed soft loop T=1, multiplier {4,16}
# Directions use seed 7100+c, constant across multipliers.
# Same protocol as long2: 1600 tokens, window 4096, dense directions.
#
# Per-model r_cal / chunk size / number of directions: results/rsweep_r.txt
# Every run is skipped if its softloop.npz already exists, and retried once,
# so the queue can be restarted after any crash without losing work.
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
CONF=results/rsweep_r.txt
PROMPT=@prompts.txt
OUTROOT=results/rsweep

# one run with one retry
sl () { # tag out K seed r extra_args...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5; shift 5
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return; }
  local try
  for try in 1 2; do
    echo "=== $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps $STEPS --dirs $K --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window 4096 --seed $seed --prompt $PROMPT \
      --direction-mode dense --out "$out" "$@" \
      && { echo "ok $out $(date +%F' '%T)"; return; }
    echo "FAILED $out (try $try) $(date +%F' '%T)"
    [ -f "$out/softloop.npz" ] && return
    sleep 20
  done
}

declare -A R KC ND
ORDER=""
while read -r tag r kc nd; do
  case "$tag" in ""|\#*) continue;; esac
  [ -n "${MODEL[$tag]:-}" ] || continue   # skip models that live on spark
  R[$tag]=$r; KC[$tag]=$kc; ND[$tag]=${nd:-128}; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== RSWEEP X11 START $(date) models:$ORDER ==="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

run_mults () { # dn feedback mult... ; shift consumed outside
  local dn=$1 fb=$2; shift 2
  local m tag K N c k r
  for m in "$@"; do
    for tag in $ORDER; do
      K=${KC[$tag]}; local D=${ND[$tag]}
      N=$(( (D + K - 1) / K ))
      r=$(awk -v a="${R[$tag]}" -v b="$m" 'BEGIN{printf "%.10g", a*b}')
      for c in $(seq 1 $N); do
        k=$(( K < D - (c-1)*K ? K : D - (c-1)*K ))
        sl "$tag" "$OUTROOT/$tag/p1/m$m/$dn/k$c" $k $((7100+c)) "$r" \
          --temp 1.0 --feedback "$fb"
      done
    done
    echo "--- finished mult=$m $dn $(date +%F' '%T) ---"
  done
}

# ---------------- AR: all 8 models, mult 2,4,8,16 ----------------
run_mults "T0/argmax" argmax 2 4 8 16

# ---------------- closed soft loop: cheap models, mult 4,16 ----------------
LOOP_ORDER="ds15 qwen25 qwen35 mamba"
FULL_ORDER="$ORDER"
ORDER="$LOOP_ORDER"
run_mults "T1.0/loop" soft 4 16
ORDER="$FULL_ORDER"

echo "=== RSWEEP X11 DONE $(date) ==="
