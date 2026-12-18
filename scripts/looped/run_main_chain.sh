#!/bin/bash
# Main experiment chain: smoke random-init -> main p0 (5 modes, 400 steps) -> rand-init p0 (5 modes, 250 steps)
# for all six models, after the R-sweeps complete.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS=/home/grego/LLM/models
RUNS=/home/grego/LLM/looped_runs
VENV=/home/grego/LLM/venv/bin/python
OLD=/home/grego/pyold.sh

# wait for the Ouro-2.6B R-sweep (last item of the calibration chain)
while ! grep -q 'RSWEEP OURO26 DONE' $RUNS/rsweep_ouro26.log 2>/dev/null; do sleep 15; done

run_model() {
  tag=$1; model=$2; family=$3; dtype=$4; py=$5
  echo "=== $tag SMOKE START $(date) ==="
  $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
      --random-init --queue scripts/looped/smoke_rand_${tag}.jsonl
  echo "=== $tag SMOKE DONE $(date) ==="
  if [ -f "$RUNS/$tag/rand_smoke/ar/softloop.npz" ] && [ -f "$RUNS/$tag/rand_smoke/loop/softloop.npz" ]; then
    smoke_ok=1
  else
    smoke_ok=0
    echo "=== $tag SMOKE FAILED (random-init outputs missing) $(date) ==="
  fi
  echo "=== $tag MAIN P0 START $(date) ==="
  $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
      --queue scripts/looped/main_p0_${tag}.jsonl
  echo "=== $tag MAIN P0 DONE $(date) ==="
  if [ "$smoke_ok" = "1" ]; then
    echo "=== $tag RAND START $(date) ==="
    $py -m chaos_llm.looped.worker --model $MODELS/$model --family $family --dtype $dtype \
        --random-init --queue scripts/looped/main_rand_${tag}.jsonl
    echo "=== $tag RAND DONE $(date) ==="
  else
    echo "=== $tag RAND SKIPPED due to smoke failure $(date) ==="
  fi
}

run_model ouro14_fp32 ByteDance_Ouro-1.4B ouro float32 "$OLD"
run_model ouro26_fp32 ByteDance_Ouro-2.6B ouro float32 "$OLD"
run_model huginn_fp32 tomg-group-umd_huginn-0125 huginn float32 "$OLD"
run_model sensenova_bf16 sensenova_SenseNova-Loop-9B sensenova bfloat16 "$VENV"
run_model inkling_bf16 thinkingmachines_Inkling-2-Mini inkling bfloat16 "$VENV"
run_model inkling_base_bf16 thinkingmachines_Inkling-2-Mini-Base inkling bfloat16 "$VENV"
echo "=== MAIN CHAIN ALL DONE $(date) ==="
