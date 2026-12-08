#!/bin/bash
# rsweep (spark): radius ladder for the 4 models that only fit on the GB10.
#   AR     : argmax feedback, dense Gaussian directions, mult {2,4,8,16,32}
#   loop   : closed soft loop T=1, mult {1,2,4,8,16}
#   replay : AR reference trajectory replayed into all perturbed prompts,
#            mult {4,16}, for ds14 and qwen314 (the a_closed/a_replay control)
# Directions use seed 7100+c, constant across multipliers.
# Same protocol as long2: 1600 tokens, window 4096, 128 directions.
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
CONF=results/rsweep_r.txt
PROMPT=@prompts.txt
OUTROOT=results/rsweep

sl () { # tag out K seed r extra_args...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5; shift 5
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return; }
  local try
  for try in 1 2; do
    echo "=== $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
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
  case " ds14 qwen314 qwen35_9b phi4 " in *" $tag "*) ;; *) continue;; esac
  R[$tag]=$r; KC[$tag]=${kc:-128}; ND[$tag]=${nd:-128}; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== RSWEEP SPARK START $(date) models:$ORDER ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true

run_mults () { # dn feedback mult...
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

# ---------------- AR ----------------
run_mults "T0/argmax" argmax 2 4 8 16 32

# ---------------- closed soft loop ----------------
run_mults "T1.0/loop" soft 1 2 4 8 16

# ---------------- replay control (needs matching AR chunk) ----------------
for m in 4 16; do
  for tag in ds14 qwen314; do
    A="$OUTROOT/$tag/p1/m$m/T0/argmax/k1"
    [ -f "$A/softloop.npz" ] || { echo "no AR for replay $tag m$m"; continue; }
    K=${KC[$tag]}; D=${ND[$tag]}
    r=$(awk -v a="${R[$tag]}" -v b="$m" 'BEGIN{printf "%.10g", a*b}')
    sl "$tag" "$OUTROOT/$tag/p1/m$m/T1.0/replay/k1" $K 7101 "$r" \
      --temp 1.0 --mode replay --replay-file "$A/softloop.npz"
  done
  echo "--- finished replay mult=$m $(date +%F' '%T) ---"
done

echo "=== RSWEEP SPARK DONE $(date) ==="
