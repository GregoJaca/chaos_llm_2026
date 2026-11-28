#!/bin/bash
# v4 campaign, x11 (T4 15 GB).  What the PI asked for:
#   * >=512 directions per (model, prompt), not 96
#   * trajectories truncated just after saturation (600 steps is enough: tau <= 360
#     for every trained model, and 600 is where the gain has flattened)
#   * several prompts, per-prompt figures and an aggregate
#   * the top-k alignment probe with enough directions
#   * the window-law test with all layers in more models (and the controls)
# Memory rule (measured on this T4): KV cache = rows x steps x layers x 2 x kv_heads
# x head_dim x 2 bytes.  At 600 steps that is ~1.1 kB per row per layer for a
# 2-kv-head model and ~4.4 kB for an 8-kv-head model, so K=256 fits for GQA-2 models
# and K=48 only for Qwen3-4B (8 kv heads).  Do NOT raise K for qwen34/phi.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python
STEPS=600

declare -A MODEL PYV DT RL LL KMODEL KN
MODEL[ds15]=~/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B; PYV[ds15]=$PY0;   DT[ds15]=float16; RL[ds15]=0.03; LL[ds15]=7,14,21,27;  KN[ds15]=2
MODEL[qwen25]=~/LLM/models--Qwen--Qwen2.5-3B-Instruct;               PYV[qwen25]=$PY;    DT[qwen25]=float16; RL[qwen25]=0.03; LL[qwen25]=9,18,27,35; KN[qwen25]=2
MODEL[qwen34]=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507;            PYV[qwen34]=$PY;    DT[qwen34]=float16; RL[qwen34]=0.03; LL[qwen34]=9,18,27,35; KN[qwen34]=11
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;                        PYV[qwen35]=$PY311; DT[qwen35]=float32; RL[qwen35]=0.03; LL[qwen35]=6,12,18,23; KN[qwen35]=4
MODEL[phi]=~/LLM/models--microsoft--Phi-4-mini-instruct;             PYV[phi]=$PY;       DT[phi]=float16; RL[phi]=0.1;  LL[phi]=8,16,24,31;  KN[phi]=8
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;              PYV[mamba]=$PY0;    DT[mamba]=float16; RL[mamba]=0.03; LL[mamba]=6,12,18,23; KN[mamba]=2
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;                 PYV[pythia]=$PY;    DT[pythia]=float16; RL[pythia]=0.1; LL[pythia]=6,12,18,23; KN[pythia]=2
MODEL[randqwen]=~/LLM/models--randqwen-g1.0;                         PYV[randqwen]=$PY0; DT[randqwen]=float16; RL[randqwen]=0.03; LL[randqwen]=7,14,21,27; KN[randqwen]=2
ORDER="ds15 qwen25 qwen34 qwen35 phi mamba pythia randqwen"
KFOR () { case $1 in qwen34) echo 48;; phi) echo 64;; qwen35) echo 128;; *) echo 256;; esac; }

sl () { # out tag temp dirs steps seed prompt mode loopdir
  local out=$1 tag=$2 temp=$3 dirs=$4 steps=$5 seed=$6 prompt=$7 mode=$8
  local loopdir=${9:-}
  [ -f "$out/softloop.npz" ] && { echo "skip $out"; return; }
  if [ "$mode" = "replay" ] && [ ! -f "$loopdir/softloop.npz" ]; then echo "no loop $out"; return; fi
  echo "=== $out T$temp K$dirs $(date)"
  local args="--model ${MODEL[$tag]} --steps $steps --temp $temp --dirs $dirs --r ${RL[$tag]} \
    --save-layers ${LL[$tag]} --dtype ${DT[$tag]} --window 4096 --seed $seed --prompt $prompt --out $out"
  if [ "$mode" = "replay" ]; then
    ${PYV[$tag]} -m chaos_llm.run_softloop $args --mode replay --replay-file "$loopdir/softloop.npz" || echo "FAILED $out"
  else
    ${PYV[$tag]} -m chaos_llm.run_softloop $args --feedback soft || echo "FAILED $out"
  fi
}

# ---------------- E0. FIRST: top-k alignment probe (32 directions, 3 tokens)
for tag in $ORDER; do
  D=results/update/topk_$tag
  [ -f "$D/topk.npz" ] && { echo "skip $D"; continue; }
  case $tag in
    ds15) RD=results/rstar/deepseek/p1;; qwen25) RD=results/rstar/qwen25_3b/p1;;
    qwen34) RD=results/rstar/qwen3_4b/p1;; qwen35) RD=results/rstar/qwen3_5/p1;;
    phi) RD=results/rstar/phi4mini/p1;; mamba) RD=results/ctrl/mamba130/a1i_txt;;
    pythia) RD=results/ctrl/pythia410/a1i_txt;; randqwen) RD=results/ctrl/randqwen_g1.0/a1i_txt;;
  esac
  echo "=== topk $tag $(date)"
  ${PYV[$tag]} -m chaos_llm.run_topk --model "${MODEL[$tag]}" --run "$RD" \
    --tokens 16,50,140 --k 10 --iters 10 --dirs 32 --r "${RL[$tag]}" --dtype "${DT[$tag]}" \
    --out "$D" || echo "FAILED topk $tag"
done

# ---------------- A. prompt 1, >=512 directions per model, T=1
for tag in $ORDER; do
  K=$(KFOR $tag); N=${KN[$tag]}
  for c in $(seq 1 $N); do
    L=results/longloop_v4/$tag/p1/k$c/loop
    R=results/longloop_v4/$tag/p1/k$c/replay
    sl "$L" "$tag" 1.0 "$K" 600 $((6000+c)) @prompts.txt loop
    sl "$R" "$tag" 1.0 "$K" 600 $((6000+c)) @prompts.txt replay "$L"
  done
done

# ---------------- B. prompts 2-4 for three models, 256 directions
for tag in ds15 qwen34 phi; do
  for p in 2 3 4; do
    for c in 1 2; do
      L=results/longloop_v4/$tag/p$p/k$c/loop
      R=results/longloop_v4/$tag/p$p/k$c/replay
      sl "$L" "$tag" 1.0 256 600 $((7000+c)) results/prompts_single/p$p.txt loop
      sl "$R" "$tag" 1.0 256 600 $((7000+c)) results/prompts_single/p$p.txt replay "$L"
    done
  done
done

# ---------------- C. T=2 and T=0.5, 256 directions
for tag in $ORDER; do
  sl results/longloop_v4/$tag/T2/loop "$tag" 2.0 256 600 8100 @prompts.txt loop
  sl results/longloop_v4/$tag/T2/replay "$tag" 2.0 256 600 8100 @prompts.txt replay results/longloop_v4/$tag/T2/loop
  sl results/longloop_v4/$tag/T0.5/loop "$tag" 0.5 256 600 8200 @prompts.txt loop
done

# ---------------- D. window law: all layers at W=100 and W=4096, plus controls
AL_D="0,1,2,3,6,9,12,18,24,27"; AL_Q25="0,1,2,3,8,16,24,35"; AL_Q34="0,1,2,3,8,16,24,35"
AL_Q35="0,1,2,3,6,12,18,23";    AL_PHI="0,1,2,3,8,16,24,31"
for tag in ds15 qwen25 qwen34 qwen35 phi; do
  case $tag in ds15) AL=$AL_D;; qwen25) AL=$AL_Q25;; qwen34) AL=$AL_Q34;; qwen35) AL=$AL_Q35;; phi) AL=$AL_PHI;; esac
  for W in 100 4096; do
    D=results/window_law/${tag}_w$W
    [ -f "$D/a1.npz" ] && { echo "skip $D"; continue; }
    echo "=== window $tag W=$W $(date)"
    ${PYV[$tag]} -m chaos_llm.run_a1 --model "${MODEL[$tag]}" --dtype "${DT[$tag]}" --prompt @prompts.txt \
      --window $W --max-new-tokens 400 --num-directions 128 --radii "${RL[$tag]}" \
      --layers "$AL" --batch-dirs 2 --out "$D" || echo "FAILED window $tag $W"
  done
done
for tag in mamba pythia randqwen; do
  for W in 100 4096; do
    D=results/window_law/${tag}_w$W
    [ -f "$D/a1.npz" ] && { echo "skip $D"; continue; }
    echo "=== window $tag W=$W $(date)"
    ${PYV[$tag]} -m chaos_llm.run_a1 --model "${MODEL[$tag]}" --dtype "${DT[$tag]}" --prompt @prompts.txt \
      --window $W --max-new-tokens 400 --num-directions 128 --radii "${RL[$tag]}" \
      --layers 0,1,2,3,6,9,12,18,23 --batch-dirs 2 --out "$D" || echo "FAILED window $tag $W"
  done
done

# ---------------- F. attention for the models missing it (skip mamba/qwen35: no usable attn)
for tag in qwen25 qwen34 phi pythia randqwen; do
  case $tag in
    qwen25) AL="0,1,2,9,18,27,35";; qwen34) AL="0,1,2,9,18,27,35";;
    phi) AL="0,1,2,8,16,24,31";;    pythia) AL="0,1,2,6,12,18,23";;
    randqwen) AL="0,1,2,7,14,21,27";;
  esac
  for W in 50 100 200; do
    D=results/update/attnv4_${tag}_w$W
    [ -f "$D/attn_frac.npz" ] && { echo "skip $D"; continue; }
    echo "=== attn $tag W=$W $(date)"
    ${PYV[$tag]} -m chaos_llm.run_attention_frac --model "${MODEL[$tag]}" --dtype "${DT[$tag]}" \
      --window "$W" --max-new-tokens 300 --layers "$AL" --out "$D" || echo "FAILED attn $tag $W"
  done
done

# ---------------- G. long horizon retries (small K: 3000 steps needs the memory)
for tag in qwen34 phi; do
  L=results/longloop_v4/$tag/long3000/loop
  R=results/longloop_v4/$tag/long3000/replay
  sl "$L" "$tag" 1.0 8 3000 9100 @prompts.txt loop
  sl "$R" "$tag" 1.0 8 3000 9100 @prompts.txt replay "$L"
done
echo "V4 X11 DONE $(date)"
