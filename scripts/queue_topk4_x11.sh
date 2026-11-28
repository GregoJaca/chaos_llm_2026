#!/bin/bash
# Dedicated top-k alignment probe, small enough to run next to the main queue.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python

run () { # tag model py dtype r rundir dirs iters
  local tag=$1 model=$2 py=$3 dt=$4 r=$5 rd=$6 dirs=${7:-8} iters=${8:-8}
  local D=results/update/topk_$tag
  [ -f "$D/topk.npz" ] && { echo "skip $D"; return; }
  echo "=== topk $tag $(date)"
  $py -m chaos_llm.run_topk --model "$model" --run "$rd" --tokens 16,140 \
    --k 8 --iters "$iters" --dirs "$dirs" --r "$r" --dtype "$dt" --out "$D" || echo "FAILED $D"
}

run ds15     ~/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B $PY0 float32 0.03 results/rstar/deepseek/p1
run qwen25   ~/LLM/models--Qwen--Qwen2.5-3B-Instruct               $PY  float32 0.03 results/rstar/qwen25_3b/p1
run qwen34   ~/LLM/models--Qwen--Qwen3-4B-Instruct-2507            $PY  float16 0.03 results/rstar/qwen3_4b/p1 8 8
run phi      ~/LLM/models--microsoft--Phi-4-mini-instruct          $PY  float16 0.1  results/rstar/phi4mini/p1 8 8
run mamba    ~/LLM/models--state-spaces--mamba-130m-hf             $PY0 float32 0.03 results/ctrl/mamba130/a1i_txt
run pythia   ~/LLM/models--EleutherAI--pythia-410m                 $PY  float32 0.1  results/ctrl/pythia410/a1i_txt
run randqwen ~/LLM/models--randqwen-g1.0                           $PY0 float32 0.03 results/ctrl/randqwen_g1.0/a1i_txt
run qwen35   ~/LLM/models--Qwen--Qwen3.5-2B                        $PY311 float32 0.03 results/rstar/qwen3_5/p1 6 6
echo "TOPK4 DONE $(date)"
