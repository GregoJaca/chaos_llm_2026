#!/bin/bash
# Phase 2 (x11): prompt replication, matched closed-loop replay, and radius /
# temperature / horizon controls for the 8 models that fit on the T4.
#
# Run only after queue_rsweep_x11.sh has exited (supervise_phase2_x11.sh
# enforces this).  Every run is skipped if its npz exists and retried once, so
# the supervisor can restart this script after any crash.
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
ND=128          # directions for prompt-level AR / loop / TF
ND_REP=64       # directions for replay controls
OUT=results/phase2
CONF=results/rsweep_r.txt
_p1=$(sed -n '1p' prompts.txt); PROMPT1=${_p1#*$'\t'}
PROMPTS=prompts_long2.txt
mkdir -p "$OUT"

# prompt k (1 = prompts.txt, k>=2 = prompts_long2.txt line k-1, tag stripped)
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
  R[$tag]=$r; KC[$tag]=$kc; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== PHASE2 X11 START $(date) models:$ORDER ==="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

wait_gpu () {
  local i used
  [ "${PHASE2_DRY:-0}" = "1" ] && return 0
  for i in $(seq 1 120); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -z "$used" ] && used=0
    [ "$used" -lt 2000 ] && return 0
    echo "wait_gpu used=${used}MiB $(date +%T)"
    sleep 30
  done
}

run_soft () { # tag out K seed r prompt extra...
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6; shift 6
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return 0; }
  if [ "${PHASE2_DRY:-0}" = "1" ]; then echo "DRY soft $tag $out K=$K seed=$seed r=$r promptlen=${#ptxt} :: $*"; return 0; fi
  local try
  for try in 1 2; do
    echo "=== $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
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

run_tf () { # tag out K seed r prompt
  local tag=$1 out=$2 K=$3 seed=$4 r=$5 ptxt=$6
  [ -f "$out/a1.npz" ] && { echo "skip $out"; return 0; }
  if [ "${PHASE2_DRY:-0}" = "1" ]; then echo "DRY tf   $tag $out K=$K seed=$seed r=$r promptlen=${#ptxt}"; return 0; fi
  local try
  for try in 1 2; do
    echo "=== tf $tag $out K=$K seed=$seed r=$r try=$try $(date +%F' '%T) ==="
    timeout 21600 ${PYV[$tag]} -m chaos_llm.run_a1 --model "${MODEL[$tag]}" \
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
# 1. Prompt 1: matched replay of the *closed-loop* reference (long2 loop).
#    Also CRN sampling control at 1600 steps, same directions as long2 loop.
# ---------------------------------------------------------------------------
wait_gpu
for tag in $ORDER; do
  K=${KC[$tag]}; N=$(nch $ND_REP $K)
  for c in $(seq 1 $N); do
    k=$(ck $K $ND_REP $c)
    L="results/long2/$tag/p1/T1.0/loop/k$c/softloop.npz"
    if [ ! -f "$L" ]; then echo "no long2 loop $tag k$c"; continue; fi
    run_soft "$tag" "$OUT/$tag/p1/T1.0/replay_loop/k$c" $k $((7000+c)) "${R[$tag]}" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- p1 matched loop replay done $(date +%F' '%T) ---"

for tag in ds15 qwen25 qwen35 randqwen mamba; do
  K=${KC[$tag]}; N=$(nch $ND $K); r=${R[$tag]}
  for c in $(seq 1 $N); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/T1.0/crn/k$c" $k $((7000+c)) "$r" "$PROMPT1" \
      --temp 1.0 --feedback sample_crn --sample-seed 7
  done
done
echo "--- p1 CRN done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# 2. Prompts 2-4: independent AR and closed loop, all models, 128 dirs.
# ---------------------------------------------------------------------------
for p in 2 3 4; do
  PTXT=$(get_prompt "$p")
  for tag in $ORDER; do
    K=${KC[$tag]}; N=$(nch $ND $K); r=${R[$tag]}
    for c in $(seq 1 $N); do
      k=$(ck $K $ND $c)
      run_soft "$tag" "$OUT/$tag/p$p/T0/argmax/k$c" $k $((7100+c)) "$r" "$PTXT" \
        --temp 1.0 --feedback argmax
    done
  done
  echo "--- p$p AR done $(date +%F' '%T) ---"
  for tag in $ORDER; do
    K=${KC[$tag]}; N=$(nch $ND $K); r=${R[$tag]}
    for c in $(seq 1 $N); do
      k=$(ck $K $ND $c)
      run_soft "$tag" "$OUT/$tag/p$p/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PTXT" \
        --temp 1.0 --feedback soft
    done
  done
  echo "--- p$p loop done $(date +%F' '%T) ---"
done

# ---------------------------------------------------------------------------
# 3. Prompts 2-4: teacher forcing, and matched-loop replay for 4 models.
# ---------------------------------------------------------------------------
for p in 2 3 4; do
  PTXT=$(get_prompt "$p")
  for tag in $ORDER; do
    r=${R[$tag]}
    # one TF pass over all 128 directions (run_a1 batches internally); the
    # matched-direction TF proxy for the ladder is replay_ar in section 5.
    run_tf "$tag" "$OUT/$tag/p$p/TF/k1" $ND 7101 "$r" "$PTXT"
  done
  echo "--- p$p TF done $(date +%F' '%T) ---"
  for tag in ds15 qwen25 mamba randqwen; do
    K=${KC[$tag]}; N=$(nch $ND_REP $K); r=${R[$tag]}
    for c in $(seq 1 $N); do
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
# 4. Closed-loop radius ladder where it is missing, with matched replay.
# ---------------------------------------------------------------------------
# randQwen: all multipliers (its loop fraction is only 37% at r_cal).
tag=randqwen; K=${KC[$tag]}
for m in 2 4 8 16; do
  r=$(mult_r "${R[$tag]}" $m)
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --feedback soft
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/rsweep/m$m/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- randqwen loop ladder done $(date +%F' '%T) ---"

# qwen34 / phi: 64 directions (matching the rsweep AR ladder) at m16.
for tag in qwen34 phi; do
  K=${KC[$tag]}; D=64; r=$(mult_r "${R[$tag]}" 16)
  for c in $(seq 1 $(nch $D $K)); do
    k=$(ck $K $D $c)
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m16/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --feedback soft
  done
  for c in $(seq 1 $(nch $D $K)); do
    k=$(ck $K $D $c)
    L="$OUT/$tag/p1/rsweep/m16/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m16/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- qwen34/phi m16 loop done $(date +%F' '%T) ---"

# pythia: m4,m16, 128 dirs.
tag=pythia; K=${KC[$tag]}
for m in 4 16; do
  r=$(mult_r "${R[$tag]}" $m)
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --feedback soft
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/rsweep/m$m/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- pythia loop ladder done $(date +%F' '%T) ---"

# ds15/qwen25/qwen35/mamba: replay at existing m4/m16 loop; loop+replay at m8.
for tag in ds15 qwen25 qwen35 mamba; do
  K=${KC[$tag]}
  for m in 4 16; do
    r=$(mult_r "${R[$tag]}" $m)
    for c in $(seq 1 $(nch $ND_REP $K)); do
      k=$(ck $K $ND_REP $c)
      L="results/rsweep/$tag/p1/m$m/T1.0/loop/k$c/softloop.npz"
      [ -f "$L" ] || { echo "no rsweep loop $tag m$m k$c"; continue; }
      run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
        --temp 1.0 --mode replay --replay-file "$L"
    done
  done
  m=8; r=$(mult_r "${R[$tag]}" $m)
  for c in $(seq 1 $(nch $ND $K)); do
    k=$(ck $K $ND $c)
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --feedback soft
  done
  for c in $(seq 1 $(nch $ND_REP $K)); do
    k=$(ck $K $ND_REP $c)
    L="$OUT/$tag/p1/rsweep/m$m/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_loop/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
      --temp 1.0 --mode replay --replay-file "$L"
  done
done
echo "--- 4-model loop ladder/replay done $(date +%F' '%T) ---"

# ---------------------------------------------------------------------------
# 5. AR replay ladder: feed the fixed AR reference token embeddings at the
#    same r and the same directions as the rsweep AR runs.  This is a strict
#    teacher-forced control (and its per-row top1_row is the matched TF
#    prediction of the first flip), but unlike run_a1 it uses the in-batch AR
#    reference so directions and reference orbit match exactly.
# ---------------------------------------------------------------------------
for m in 4 16; do
  for tag in $ORDER; do
    K=${KC[$tag]}; D=${ND_REP}
    # rsweep bounds the number of AR directions: 64 for qwen34/phi, 128 else.
    case "$tag" in qwen34|phi) Dmax=64;; *) Dmax=128;; esac
    [ "$D" -gt "$Dmax" ] && D=$Dmax
    r=$(mult_r "${R[$tag]}" $m)
    for c in $(seq 1 $(nch $D $K)); do
      k=$(ck $K $D $c)
      A="results/rsweep/$tag/p1/m$m/T0/argmax/k$c/softloop.npz"
      [ -f "$A" ] || { echo "no rsweep AR $tag m$m k$c"; continue; }
      run_soft "$tag" "$OUT/$tag/p1/rsweep/m$m/T1.0/replay_ar/k$c" $k $((7100+c)) "$r" "$PROMPT1" \
        --temp 1.0 --mode replay --replay-file "$A"
    done
  done
  echo "--- AR replay m$m done $(date +%F' '%T) ---"
done

# ---------------------------------------------------------------------------
# 6. Temperature sweep at 1600 steps / 128 dirs (two extra temperatures).
# ---------------------------------------------------------------------------
for T in 0.35 2.0; do
  for tag in ds15 qwen25 randqwen mamba; do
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
# 7. Longer horizon (3000) for the slow loop cases.
# ---------------------------------------------------------------------------
STEPS_LONG=3000
if [ "${PHASE2_DRY:-0}" = "1" ]; then
  echo "DRY long3000 ds15 randqwen"
else
# 3000 steps at 64 directions OOMed on the 15 GB T4, so run in 16-direction
# chunks (4 chunks for the loop, 2 for the replay).  Each chunk has its own
# seed, hence its own independent directions, exactly like the other ladders.
ND_LONG=16
for tag in ds15 randqwen; do
  K=${KC[$tag]}; r=${R[$tag]}
  for c in 1 2 3 4; do
    k=$ND_LONG
    [ -f "$OUT/$tag/p1/long3000/T1.0/loop/k$c/softloop.npz" ] && continue
    echo "=== long $tag loop k$c r=$r $(date +%F' '%T) ==="
    timeout 30000 ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps $STEPS_LONG --dirs $k --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window $WINDOW --seed $((7100+c)) --prompt "$PROMPT1" \
      --direction-mode dense --temp 1.0 --feedback soft \
      --out "$OUT/$tag/p1/long3000/T1.0/loop/k$c" || echo "FAILED long $tag k$c"
  done
  for c in 1 2; do
    k=$ND_LONG
    L="$OUT/$tag/p1/long3000/T1.0/loop/k$c/softloop.npz"
    [ -f "$L" ] || continue
    [ -f "$OUT/$tag/p1/long3000/T1.0/replay_loop/k$c/softloop.npz" ] && continue
    echo "=== long $tag replay k$c $(date +%F' '%T) ==="
    timeout 30000 ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
      --steps $STEPS_LONG --dirs $k --r "$r" --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window $WINDOW --seed $((7100+c)) --prompt "$PROMPT1" \
      --direction-mode dense --temp 1.0 --mode replay --replay-file "$L" \
      --out "$OUT/$tag/p1/long3000/T1.0/replay_loop/k$c" || echo "FAILED long replay $tag k$c"
  done
done
fi
echo "--- long3000 done $(date +%F' '%T) ---"

echo "=== PHASE2 X11 DONE $(date) ==="
