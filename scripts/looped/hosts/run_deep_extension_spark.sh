#!/bin/bash
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
OLD=/home/grego/pyold.sh
PY=/home/grego/LLM/venv/bin/python
MODELS=/home/grego/LLM/models
RUNS=/home/grego/LLM/looped_runs
LOG=$RUNS/deep_extension_master.log
DEADLINE=1798304436
mkdir -p "$RUNS"
: > "$LOG"
exec 9>/home/grego/deep_campaign_spark.lock
# Do not compete with the first-wave master. The lock is inherited by its workers.
flock -w 172800 9 || { echo "initial campaign still holds lock; extension not started" >> "$LOG"; exit 1; }
echo "=== EXTENSION START $(date) deadline=$(date -d @$DEADLINE) ===" >> "$LOG"

run_queue() {
  tag=$1; queue=$2; random=$3
  [ "$(date +%s)" -ge "$DEADLINE" ] && return 0
  case $tag in
    ouro14_fp32) model=ByteDance_Ouro-1.4B; family=ouro; py=$OLD ;;
    ouro26_fp32) model=ByteDance_Ouro-2.6B; family=ouro; py=$OLD ;;
    huginn_fp32) model=tomg-group-umd_huginn-0125; family=huginn; py=$OLD ;;
    sensenova_fp32) model=sensenova_SenseNova-Loop-9B; family=sensenova; py=$PY ;;
    inkling_fp32) model=thinkingmachines_Inkling-2-Mini; family=inkling; py=$PY ;;
    inkling_base_fp32) model=thinkingmachines_Inkling-2-Mini-Base; family=inkling; py=$PY ;;
    *) echo "unknown tag $tag" >> "$LOG"; return 1 ;;
  esac
  qlog=$RUNS/deep_extension_${queue%.jsonl}.log
  echo "=== $tag $queue START $(date) ===" >> "$LOG"
  timeout 2h $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family \
      --dtype float32 $random --queue scripts/looped/$queue >> "$qlog" 2>&1
  status=$?
  if [ "$status" -ne 0 ] && [ "$(date +%s)" -lt "$DEADLINE" ]; then
    echo "=== $tag $queue RETRY status=$status $(date) ===" >> "$LOG"
    timeout 2h $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family \
        --dtype float32 $random --queue scripts/looped/$queue >> "$qlog" 2>&1 || true
  fi
  echo "=== $tag $queue DONE status=$status $(date) ===" >> "$LOG"
}

for pass in 1 2; do
for spec in smoke_component:smoke_component R_recover:R_sweep R_states_prompt:R_states_prompt R_states_high:R_states_high R_sweep_high:R_sweep_high temp_R:temp_R sample:sample sample_shared:sample_shared alpha_prompt:alpha_prompt long_R:long R_states_seed:R_states_seed temp_escape:temp_escape R_key_more:R_key_more temp_R_prompt:temp_R_prompt long_replicate:long_replicate R_key_more2:R_key_more2 R_states_prompt_more:R_states_prompt_more temp_R_prompt_more:temp_R_prompt_more component:component component_dose:component_dose long_more:long_more; do
  stem=${spec#*:}
  for tag in ouro14_fp32 ouro26_fp32 huginn_fp32 sensenova_fp32 inkling_fp32 inkling_base_fp32; do
    queue=ext_${stem}_${tag}.jsonl
    if [ -f scripts/looped/$queue ]; then run_queue $tag $queue ""; fi
  done
done
for phase in temp_R_rand temp_escape_rand temp_R_prompt_rand temp_R_prompt_more_rand; do
  for tag in ouro14_fp32 ouro26_fp32; do
    queue=ext_${phase}_${tag}.jsonl
    if [ -f scripts/looped/$queue ]; then run_queue $tag $queue "--random-init --init-seed 7101"; fi
  done
done
done

echo "=== EXTENSION ALL QUEUES DONE $(date) ===" >> "$LOG"
