#!/bin/bash
set -u
cd /u0/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/u0/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
PY=/u0/grego/LLM/venv_tf/bin/python
MODEL=/u0/grego/LLM/models_looped/ByteDance_Ouro-1.4B
RUNS=/u0/grego/LLM/looped_runs_x11
LOG=$RUNS/deep_extension_master.log
DEADLINE=1798304436
mkdir -p "$RUNS"
: > "$LOG"
exec 9>/home/grego/deep_campaign_x11.lock
flock -w 172800 9 || { echo "initial x11 campaign still holds lock" >> "$LOG"; exit 1; }
echo "=== X11 EXTENSION START $(date) deadline=$(date -d @$DEADLINE) ===" >> "$LOG"

run_queue() {
  queue=$1; random=$2
  [ "$(date +%s)" -ge "$DEADLINE" ] && return 0
  qlog=$RUNS/deep_extension_${queue%.jsonl}.log
  echo "=== $queue START $(date) ===" >> "$LOG"
  timeout 2h $PY -m chaos_llm.looped.worker --model $MODEL --family ouro --dtype float32 \
      $random --queue scripts/looped/$queue >> "$qlog" 2>&1
  status=$?
  if [ "$status" -ne 0 ] && [ "$(date +%s)" -lt "$DEADLINE" ]; then
    echo "=== $queue RETRY status=$status $(date) ===" >> "$LOG"
    timeout 2h $PY -m chaos_llm.looped.worker --model $MODEL --family ouro --dtype float32 \
        $random --queue scripts/looped/$queue >> "$qlog" 2>&1 || true
  fi
  echo "=== $queue DONE status=$status $(date) ===" >> "$LOG"
}

for pass in 1 2; do
for queue in xext_smoke_component.jsonl xext_highR_retry.jsonl xext_R_prompt.jsonl xext_states.jsonl xext_long.jsonl xext_temp_R.jsonl xext_temp_R_rand.jsonl xext_temp_escape.jsonl xext_temp_escape_rand.jsonl xext_sample.jsonl xext_sample_shared.jsonl xext_alpha_prompt.jsonl xext_key_seed.jsonl xext_states_seed.jsonl xext_long_prompt_seed.jsonl xext_layer.jsonl xext_component.jsonl xext_component_dose.jsonl xext_allrows.jsonl xext_reserve_key.jsonl xext_reserve_long.jsonl xext_reserve_temp.jsonl xext_reserve_temp_rand.jsonl; do
  case $queue in
    *rand*) random="--random-init --init-seed 7101" ;;
    *) random="" ;;
  esac
  run_queue $queue "$random"
done
done

echo "=== X11 EXTENSION ALL QUEUES DONE $(date) ===" >> "$LOG"
