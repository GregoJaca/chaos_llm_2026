#!/bin/bash
# Phase 2 (spark): prompt replication, matched closed-loop replay, and radius /
# temperature / horizon controls for the four large models.
#
# Run only after queue_rsweep_spark.sh has exited (supervise_phase2_spark.sh
# enforces this).  Every run is skipped if its npz exists and retried once.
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
PROMPTS=prompts_long2.txt
mkdir -p "$OUT"

get_prompt () {
  local k=$1 line
  if [ "$k" -eq 1 ]; then
    printf '%s' "$PROMPT1"
  else
    line=$(sed -n "$((k-1))p" "$PROMPTS")
    printf '%s' "${line#*$'\t'}"
  fi
}
nch () { echo $(( ($1 + $2 - 1) / $2 )); }
mult_r () { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.10g", a*b}'; }
ck () { local K=$1 nd=$2 c=$3; local left=$(( nd - (c-1)*K )); [ "$left" -lt "$K" ] && echo "$left" || echo "$K"; }

declare -A R KC
ORDER=""
while read -r tag r kc nd; do
  case "$tag" in ""|\#*) continue;; esac
  [ -n "${MODEL[$tag]:-}" ] || continue
  R[$tag]=$r; KC[$tag]=${kc:-128}; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== PHASE2 SPARK START $(date) models:$ORDER ==="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true

run_soft () { # tag out K seed r prompt extra...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  if [ "${PHASE2_DRY:-0}" = "1" ]; then echo "DRY soft $tag $out K=$K seed=$seed r=$r promptlen=${#ptxt} :: $*"; return 0; fi
  local try
  for try in 1 2; do
    echo "=== $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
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

run_tf () {
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6
  [ -f "$out/a1.npz" ] && { echo "skip $out"; return 0; }
  if [ "${PHASE2_DRY:-0}" = "1" ]; then echo "DRY tf   $tag $out K=$K seed=$seed r=$r promptlen=${#ptxt}"; return 0; fi
  local try
  for try in 1 2; do
    echo "=== tf $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    timeout 21600 $PY -m chaos_llm.run_a1 --model "${MODEL[$tag]}" \
      --dtype "${DT[$tag]}" --prompt "$ptxt" --window $WINDOW \
      --max-new-tokens $STEPS --num-directions $K --radii "$r" \
      --layers "${LL[$tag]}" --dense --batch-dirs 2 --seed $seed --out "$out" \
      && { echo "ok $out $(date +%F' '%T)"; return 0; }
    echo "FAILED $out (try $try) $(date +%F' '%T)"
    [ -f "$out/a1.npz" ] && return 0
    sleep 20
  done
  return 1
}

# ---------------------------------------------------------------------------
# 1. Prompt 1: matched closed-loop replay, and CRN at 1600 steps.
# ---------------------------------------------------------------------------
for tag in $ORDER; do
  L="results/long2/$tag/p1/T1.0/loop/k1/softloop.npz"
  [ -f "$L" ] || { echo "no long2 loop $tag"; continue; }
  run_soft "$tag" "$OUT/$tag/p1/T1.0/replay_loop/k1" $ND_REP 7001 "${R[$tag]}" "$PROMPT1" \
    --temp 1.0 --mode replay --replay-file "$L"
done
echo "--- p1 matched loop replay done $(date +%F' '%T) ---"

for tag in $ORDER; do
  K=${KC[$tag]}
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/T1.0/crn/k$c" $k $((7000+c)) "${R[$tag]}" "$PROMPT1" \
      --temp 1.0 --feedback sample_crn --sample-seed 7
  done
done
echo "--- p1 CRN done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# 2. Prompts 2-7: AR, closed loop, teacher forcing, matched-loop replay.
# ---------------------------------------------------------------------------
for p in 2 3 4 5 6 7; do
  PTXT=$(get_prompt "$p")
  for tag in $ORDER; do
    K=${KC[$tag]}; r=${R[$tag]}
    for c in $(seq 1 $(nch $ND $K)); do
      k=$(ck $K $ND $c)
      run_soft "$tag" "$OUT/$tag/p$p/T0/argmax/k$c" $k $((7100+c)) "$r" "$PTXT" \
        --temp 1.0 --feedback argmax
    done
  done
  echo "--- p$p AR done $(date +%F' '%T) ---"
  for tag in $ORDER; do
    K=${KC[$tag]}; r=${R[$tag]}
    for c in $(seq 1 $(nch $ND $K)); do
      k=$(ck $K $ND $c)
      run_soft "$tag" "$OUT/$tag/p$p/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PTXT" \
        --temp 1.0 --feedback soft
    done
  done
  echo "--- p$p loop done $(date +%F' '%T) ---"
  for tag in $ORDER; do
    K=${KC[$tag]}; r=${R[$tag]}
    for c in $(seq 1 $(nch $ND $K)); do
      k=$(ck $K $ND $c)
      run_tf "$tag" "$OUT/$tag/p$p/TF/k$c" $k $((7100+c)) "$r" "$PTXT"
    done
  done
  echo "--- p$p TF done $(date +%F' '%T) ---"
  for tag in $ORDER; do
    K=${KC[$tag]}; r=${R[$tag]}
    for c in $(seq 1 $(nch $ND_REP $K)); do
      k=$(ck $K $ND_REP $c)
      L="$OUT/$tag/p$p/T1.0/loop/k$c/softloop.npz"
      [ -f "$L" ] || { echo "no loop $tag p$p k$c"; continue; }
      run_soft "$tag" "$OUT/$tag/p$p/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PTXT" \
        --temp 1.0 --mode replay --replay-file "$L"
    done
  done
  echo "--- p$p replay done $(date +%F' '%T) ---"
done

# ---------------------------------------------------------------------------
# 3. Closed-loop radius ladder with matched replay (loop exists in rsweep).
# ---------------------------------------------------------------------------
for m in 1 2 4 8 16; do
  for tag in $ORDER; do
    K=${KC[$tag]}; r=$(mult_r "${R[$tag]}" $m)
    L="results/rsweep/$tag/p1/m$m/T1.0/loop/k1/softloop.npz"
    [ -f "$L" ] || { echo "no rsweep loop $tag m$m"; continue; }
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_loop/k1" $ND_REP 7101 "$r" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$L"
  done
  echo "--- loop replay m$m done $(date +%F' '%T) ---"
done

# ---------------------------------------------------------------------------
# 4. AR replay ladder (strict fixed-input control) + TF response at same r.
# ---------------------------------------------------------------------------
for m in 2 4 8 16; do
  for tag in $ORDER; do
    r=$(mult_r "${R[$tag]}" $m)
    A="results/rsweep/$tag/p1/m$m/T0/argmax/k1/softloop.npz"
    [ -f "$A" ] || { echo "no rsweep AR $tag m$m"; continue; }
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_ar/k1" $ND_REP 7101 "$r" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$A"
  done
  echo "--- AR replay m$m done $(date +%F' '%T) ---"
done

for m in 2 4 8 16; do
  for tag in $ORDER; do
    K=${KC[$tag]}; r=$(mult_r "${R[$tag]}" $m)
    run_tf "$tag" "$OUT/$tag/p1/rsweep/m$m/TF/k1" $K 7101 "$r" "$PROMPT1"
  done
done
echo "--- TF ladder done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# 5. Temperature sweep at 1600 steps / 128 dirs.
# ---------------------------------------------------------------------------
for T in 0.35 0.5 2.0; do
  for tag in $ORDER; do
    K=${KC[$tag]}; r=${R[$tag]}
    for c in $(seq 1 $(nch $ND $K)); do
      k=$(ck $K $ND $c)
      run_soft "$tag" "$OUT/$tag/p1/T$T/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
        --temp $T --feedback soft
    done
    for c in $(seq 1 $(nch $ND_REP $K)); do
      k=$(ck $K $ND_REP $c)
      L="$OUT/$tag/p1/T$T/loop/k$c/softloop.npz"
      [ -f "$L" ] || continue
      run_soft "$tag" "$OUT/$tag/p1/T$T/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
        --temp $T --mode replay --replay-file "$L"
    done
  done
  echo "--- T=$T done $(date +%F' '%T) ---"
done

# ---------------------------------------------------------------------------
# 6. Longer horizon (3000) for all four models.
# ---------------------------------------------------------------------------
STEPS_LONG=3000
if [ "${PHASE2_DRY:-0}" = "1" ]; then
  echo "DRY long3000 $ORDER"
else
for tag in $ORDER; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    out="$OUT/$tag/p1/long3000/T1.0/loop/k$c"
    [ -f "$out/softloop.npz" ] && continue
    echo "=== long $tag loop k$c r=$r $(date +%F' '%T) ==="
    timeout 30000 $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps $STEPS_LONG --dirs $k --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window $WINDOW --seed $((7100+c)) --prompt "$PROMPT1" \
      --direction-mode dense --temp 1.0 --feedback soft --out "$out" \
      || echo "FAILED long $tag k$c"
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/long3000/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    out="$OUT/$tag/p1/long3000/T1.0/replay_loop/k$c"
    [ -f "$out/softloop.npz" ] && continue
    echo "=== long $tag replay k$c $(date +%F' '%T) ==="
    timeout 30000 $PY -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps $STEPS_LONG --dirs $k --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window $WINDOW --seed $((7100+c)) --prompt "$PROMPT1" \
      --direction-mode dense --temp 1.0 --mode replay --replay-file "$L" --out "$out" \
      || echo "FAILED long replay $tag k$c"
  done
done
fi
echo "--- long3000 done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# 7. 512 AR directions for the two 14B models (resolve censored fractions).
# ---------------------------------------------------------------------------
for tag in ds14 qwen314; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in 1 2 3 4; do
    k=$K
    run_soft "$tag" "$OUT/$tag/p1/k512/T0/argmax/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --feedback argmax
  done
done
echo "--- 512-dir AR done $(date +%F' '%T) ---"

echo "=== PHASE2 SPARK DONE $(date) ==="
