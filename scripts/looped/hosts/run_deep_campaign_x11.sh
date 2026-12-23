#!/bin/bash
set -u
cd /u0/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/u0/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
PY=/u0/grego/LLM/venv_tf/bin/python
MODELS=/u0/grego/LLM/models_looped
RUNS=/u0/grego/LLM/looped_runs_x11
LOG=$RUNS/deep_campaign_master.log
mkdir -p "$RUNS"
: > "$LOG"
exec 9>/home/grego/deep_campaign_x11.lock
flock -n 9 || { echo "another deep campaign is running" >> "$LOG"; exit 1; }

run_queue() {
  queue=$1; random=$2
  echo "=== $queue START $(date) ===" >> "$LOG"
  qlog=$RUNS/deep_campaign_${queue%.jsonl}.log
  if ! timeout 24h $PY -m chaos_llm.looped.worker --model $MODELS/ByteDance_Ouro-1.4B \
       --family ouro --dtype float32 $random --queue scripts/looped/$queue >> "$qlog" 2>&1; then
    echo "=== $queue RETRY $(date) ===" >> "$LOG"
    timeout 24h $PY -m chaos_llm.looped.worker --model $MODELS/ByteDance_Ouro-1.4B \
       --family ouro --dtype float32 $random --queue scripts/looped/$queue >> "$qlog" 2>&1 || true
  fi
  echo "=== $queue DONE $(date) ===" >> "$LOG"
  touch "$RUNS/deep_campaign_${queue%.jsonl}.done"
}

# Independent long-horizon host: map recurrence depth well beyond the Spark grid.
run_queue x11_camp_R_ouro14_fp32.jsonl ""
run_queue x11_camp_alpha_ouro14_fp32.jsonl ""
run_queue x11_camp_key_ouro14_fp32.jsonl ""
run_queue x11_camp_temp_ouro14_fp32.jsonl ""
run_queue x11_camp_temp_rand_ouro14_fp32.jsonl "--random-init --init-seed 7101"

echo "=== DEEP CAMPAIGN X11 ALL DONE $(date) ===" >> "$LOG"
