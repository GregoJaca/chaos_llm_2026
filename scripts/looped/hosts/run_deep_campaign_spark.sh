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
LOG=$RUNS/deep_campaign_master.log
: > "$LOG"
exec 9>/home/grego/deep_campaign_spark.lock
flock -n 9 || { echo "another deep campaign is running" >> "$LOG"; exit 1; }

run_queue() {
  tag=$1; model=$2; family=$3; queue=$4; py=$5; random=$6
  echo "=== $tag $queue START $(date) ===" >> "$LOG"
  qlog=$RUNS/deep_campaign_${queue%.jsonl}.log
  if ! timeout 18h $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype float32 \
       $random --queue scripts/looped/$queue >> "$qlog" 2>&1; then
    echo "=== $tag $queue RETRY $(date) ===" >> "$LOG"
    timeout 18h $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype float32 \
       $random --queue scripts/looped/$queue >> "$qlog" 2>&1 || true
  fi
  echo "=== $tag $queue DONE $(date) ===" >> "$LOG"
  touch /home/grego/LLM/looped_runs/deep_campaign_${queue%.jsonl}.done
}

# Broad recurrence-depth grids first: they identify the transition cells.
run_queue ouro14_fp32 ByteDance_Ouro-1.4B ouro camp_R_ouro14_fp32.jsonl "$OLD" ""
run_queue ouro26_fp32 ByteDance_Ouro-2.6B ouro camp_R_ouro26_fp32.jsonl "$OLD" ""
run_queue huginn_fp32 tomg-group-umd_huginn-0125 huginn camp_R_huginn_fp32.jsonl "$OLD" ""
run_queue sensenova_fp32 sensenova_SenseNova-Loop-9B sensenova camp_R_sensenova_fp32.jsonl "$PY" ""
run_queue inkling_fp32 thinkingmachines_Inkling-2-Mini inkling camp_R_inkling_fp32.jsonl "$PY" ""
run_queue inkling_base_fp32 thinkingmachines_Inkling-2-Mini-Base inkling camp_R_inkling_base_fp32.jsonl "$PY" ""

# Readout-state grids for geometry, closure, periodicity, and response curves.
for tag in ouro14_fp32 ouro26_fp32 huginn_fp32 sensenova_fp32 inkling_fp32 inkling_base_fp32; do
  case $tag in
    ouro14_fp32) model=ByteDance_Ouro-1.4B; family=ouro; py=$OLD ;;
    ouro26_fp32) model=ByteDance_Ouro-2.6B; family=ouro; py=$OLD ;;
    huginn_fp32) model=tomg-group-umd_huginn-0125; family=huginn; py=$OLD ;;
    sensenova_fp32) model=sensenova_SenseNova-Loop-9B; family=sensenova; py=$PY ;;
    inkling_fp32) model=thinkingmachines_Inkling-2-Mini; family=inkling; py=$PY ;;
    inkling_base_fp32) model=thinkingmachines_Inkling-2-Mini-Base; family=inkling; py=$PY ;;
  esac
  run_queue $tag $model $family camp_states_${tag}.jsonl "$py" ""
done

# Key-cell seed and direction replication.
for tag in ouro14_fp32 ouro26_fp32 huginn_fp32 sensenova_fp32 inkling_fp32 inkling_base_fp32; do
  case $tag in
    ouro14_fp32) model=ByteDance_Ouro-1.4B; family=ouro; py=$OLD ;;
    ouro26_fp32) model=ByteDance_Ouro-2.6B; family=ouro; py=$OLD ;;
    huginn_fp32) model=tomg-group-umd_huginn-0125; family=huginn; py=$OLD ;;
    sensenova_fp32) model=sensenova_SenseNova-Loop-9B; family=sensenova; py=$PY ;;
    inkling_fp32) model=thinkingmachines_Inkling-2-Mini; family=inkling; py=$PY ;;
    inkling_base_fp32) model=thinkingmachines_Inkling-2-Mini-Base; family=inkling; py=$PY ;;
  esac
  run_queue $tag $model $family camp_key_${tag}.jsonl "$py" ""
done

# Continuous-feedback interpolation.
for tag in ouro14_fp32 ouro26_fp32 huginn_fp32 sensenova_fp32 inkling_fp32 inkling_base_fp32; do
  case $tag in
    ouro14_fp32) model=ByteDance_Ouro-1.4B; family=ouro; py=$OLD ;;
    ouro26_fp32) model=ByteDance_Ouro-2.6B; family=ouro; py=$OLD ;;
    huginn_fp32) model=tomg-group-umd_huginn-0125; family=huginn; py=$OLD ;;
    sensenova_fp32) model=sensenova_SenseNova-Loop-9B; family=sensenova; py=$PY ;;
    inkling_fp32) model=thinkingmachines_Inkling-2-Mini; family=inkling; py=$PY ;;
    inkling_base_fp32) model=thinkingmachines_Inkling-2-Mini-Base; family=inkling; py=$PY ;;
  esac
  run_queue $tag $model $family camp_alpha_${tag}.jsonl "$py" ""
done

# High-temperature trained and random controls.
run_queue ouro14_fp32 ByteDance_Ouro-1.4B ouro camp_temp_ouro14_fp32.jsonl "$OLD" ""
run_queue ouro26_fp32 ByteDance_Ouro-2.6B ouro camp_temp_ouro26_fp32.jsonl "$OLD" ""
run_queue inkling_fp32 thinkingmachines_Inkling-2-Mini inkling camp_temp_inkling_fp32.jsonl "$PY" ""
run_queue inkling_base_fp32 thinkingmachines_Inkling-2-Mini-Base inkling camp_temp_inkling_base_fp32.jsonl "$PY" ""
run_queue ouro14_fp32 ByteDance_Ouro-1.4B ouro camp_temp_rand_ouro14_fp32.jsonl "$OLD" "--random-init --init-seed 7101"
run_queue ouro26_fp32 ByteDance_Ouro-2.6B ouro camp_temp_rand_ouro26_fp32.jsonl "$OLD" "--random-init --init-seed 7101"

# Dense layer-by-pass time series.
for tag in ouro14_fp32 ouro26_fp32 huginn_fp32 sensenova_fp32 inkling_fp32 inkling_base_fp32; do
  case $tag in
    ouro14_fp32) model=ByteDance_Ouro-1.4B; family=ouro; py=$OLD ;;
    ouro26_fp32) model=ByteDance_Ouro-2.6B; family=ouro; py=$OLD ;;
    huginn_fp32) model=tomg-group-umd_huginn-0125; family=huginn; py=$OLD ;;
    sensenova_fp32) model=sensenova_SenseNova-Loop-9B; family=sensenova; py=$PY ;;
    inkling_fp32) model=thinkingmachines_Inkling-2-Mini; family=inkling; py=$PY ;;
    inkling_base_fp32) model=thinkingmachines_Inkling-2-Mini-Base; family=inkling; py=$PY ;;
  esac
  run_queue $tag $model $family camp_layer_${tag}.jsonl "$py" ""
done

# All-row perturbation-subspace maps.
for tag in ouro14_fp32 ouro26_fp32 huginn_fp32 sensenova_fp32 inkling_fp32 inkling_base_fp32; do
  case $tag in
    ouro14_fp32) model=ByteDance_Ouro-1.4B; family=ouro; py=$OLD ;;
    ouro26_fp32) model=ByteDance_Ouro-2.6B; family=ouro; py=$OLD ;;
    huginn_fp32) model=tomg-group-umd_huginn-0125; family=huginn; py=$OLD ;;
    sensenova_fp32) model=sensenova_SenseNova-Loop-9B; family=sensenova; py=$PY ;;
    inkling_fp32) model=thinkingmachines_Inkling-2-Mini; family=inkling; py=$PY ;;
    inkling_base_fp32) model=thinkingmachines_Inkling-2-Mini-Base; family=inkling; py=$PY ;;
  esac
  run_queue $tag $model $family camp_allrows_${tag}.jsonl "$py" ""
done

echo "=== DEEP CAMPAIGN SPARK ALL DONE $(date) ===" >> "$LOG"
