#!/bin/bash
# x11 companion chain: Ouro temperature and radius-R grids.
set -u
cd /u0/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/u0/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/u0/grego/LLM/venv_tf/bin/python
MODELS=/home/grego/LLM/models_looped
LOG=/home/grego/LLM/looped_runs_x11/chain.log
mkdir -p /home/grego/LLM/looped_runs_x11
: > "$LOG"
run() {
  tag=$1; model=$2; queue=$3
  echo "=== $tag START $(date) ===" >> "$LOG"
  $PY -m chaos_llm.looped.worker --model $MODELS/$model --family ouro --dtype float32 \
      --queue scripts/looped/$queue >> "$LOG" 2>&1
  echo "=== $tag DONE $(date) ===" >> "$LOG"
}
run ouro14_temp ByteDance_Ouro-1.4B temp_ouro14_fp32.jsonl
run ouro26_temp ByteDance_Ouro-2.6B temp_ouro26_fp32.jsonl
run ouro14_rR ByteDance_Ouro-1.4B rR_ouro14_fp32.jsonl
run ouro26_rR ByteDance_Ouro-2.6B rR_ouro26_fp32.jsonl
echo "=== X11 CHAIN ALL DONE $(date) ===" >> "$LOG"
