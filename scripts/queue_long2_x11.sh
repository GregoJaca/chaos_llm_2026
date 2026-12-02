#!/bin/bash
# long2 campaign (x11): dense-Gaussian directions, matched r per model,
# 128 directions x 1600 generated tokens for four modes:
#   AR     independent autoregressive (argmax feedback)
#   loop   closed soft loop (T=1)
#   TF     teacher forced (run_a1_long)
#   replay replay of the AR reference trajectory into all perturbed prompts
#
# Order is mode-major (all models' AR first) so a truncated queue still yields
# a complete cross-model panel for the primary mode.
#
# Per-model r and chunk size come from results/long2_r.txt:  <tag> <r> <kchunk>
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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
DIRS=128
CONF=results/long2_r.txt
PROMPT=@prompts.txt

sl () { # tag out K seed extra_args...
  local tag=$1 out=$2 K=$3 seed=$4; shift 4
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return; }
  echo "=== $tag $(basename $(dirname $out))/$(basename $out) K=$K r=${R[$tag]} $(date) ==="
  ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" \
    --steps $STEPS --dirs $K --r "${R[$tag]}" --save-layers "${LL[$tag]}" \
    --dtype "${DT[$tag]}" --window 4096 --seed $seed --prompt $PROMPT \
    --direction-mode dense --out "$out" "$@" || echo "FAILED $out"
}

declare -A R KC
ORDER=""
while read -r tag r kc; do
  case "$tag" in ""|\#*) continue;; esac
  [ -n "${MODEL[$tag]:-}" ] || continue   # skip models that live on the other host
  R[$tag]=$r; KC[$tag]=$kc; ORDER="$ORDER $tag"
done < "$CONF"
echo "=== LONG2 X11 START $(date) models:$ORDER ==="

nchunks () { echo $(( (DIRS + ${KC[$1]} - 1) / ${KC[$1]} )); }

# ---------------- AR ----------------
for tag in $ORDER; do
  N=$(nchunks $tag); K=${KC[$tag]}
  for c in $(seq 1 $N); do
    k=$(( K < DIRS - (c-1)*K ? K : DIRS - (c-1)*K ))
    sl "$tag" "results/long2/$tag/p1/T0/argmax/k$c" $k $((7000+c)) --temp 1.0 --feedback argmax
  done
done

# ---------------- closed soft loop ----------------
for tag in $ORDER; do
  N=$(nchunks $tag); K=${KC[$tag]}
  for c in $(seq 1 $N); do
    k=$(( K < DIRS - (c-1)*K ? K : DIRS - (c-1)*K ))
    sl "$tag" "results/long2/$tag/p1/T1.0/loop/k$c" $k $((7000+c)) --temp 1.0 --feedback soft
  done
done

# ---------------- teacher forced ----------------
for tag in $ORDER; do
  D=results/long2/$tag/p1/TF
  [ -f "$D/a1.npz" ] && { echo "skip tf $tag"; continue; }
  echo "=== tf $tag r=${R[$tag]} $(date) ==="
  ${PYV[$tag]} -m chaos_llm.run_a1 --model "${MODEL[$tag]}" \
    --dtype "${DT[$tag]}" --prompt "$PROMPT" --window 4096 \
    --max-new-tokens "$STEPS" --num-directions "$DIRS" --radii "${R[$tag]}" \
    --layers "${LL[$tag]}" --dense --batch-dirs 2 \
    --seed 7000 --out "$D" || echo "FAILED tf $tag"
done

# ---------------- replay (needs the AR npz of the same chunk) ----------------
# 64 directions are enough for the replay control, and they are the *same*
# directions as the first 64 AR directions (same seed, same RNG stream).
DIRS_REPLAY=64
for tag in $ORDER; do
  K=${KC[$tag]}; N=$(( (DIRS_REPLAY + K - 1) / K ))
  for c in $(seq 1 $N); do
    k=$(( K < DIRS_REPLAY - (c-1)*K ? K : DIRS_REPLAY - (c-1)*K ))
    A=results/long2/$tag/p1/T0/argmax/k$c
    [ -f "$A/softloop.npz" ] || { echo "no AR for replay $tag k$c"; continue; }
    sl "$tag" "results/long2/$tag/p1/T1.0/replay/k$c" $k $((7000+c)) \
      --temp 1.0 --mode replay --replay-file "$A/softloop.npz"
  done
done

echo "=== LONG2 X11 DONE $(date) ==="
