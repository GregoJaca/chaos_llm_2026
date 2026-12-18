#!/bin/bash
# Sequential calibration/validation/R-sweep stage after the Ouro-2.6B sweep.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS=/home/grego/LLM/models
RUNS=/home/grego/LLM/looped_runs
VENV=/home/grego/LLM/venv/bin/python

while pgrep -f 'looped.worker.*Ouro-2.6B' > /dev/null; do sleep 5; done

echo "=== INKLING MORE SWEEP START $(date) ==="
$VENV -m chaos_llm.looped.worker --model $MODELS/thinkingmachines_Inkling-2-Mini --family inkling --dtype bfloat16 --queue scripts/looped/sweep_inkling_more_queue.jsonl
echo "=== INKLING MORE SWEEP DONE $(date) ==="

echo "=== INKLING BASE SWEEP START $(date) ==="
$VENV -m chaos_llm.looped.worker --model $MODELS/thinkingmachines_Inkling-2-Mini-Base --family inkling --dtype bfloat16 --queue scripts/looped/sweep_inkling_base_queue.jsonl
echo "=== INKLING BASE SWEEP DONE $(date) ==="

echo "=== INKLING VALIDATE START $(date) ==="
$VENV scripts/looped/validate_inkling_batch.py $MODELS/thinkingmachines_Inkling-2-Mini
echo "=== INKLING VALIDATE DONE $(date) ==="

echo "=== RSWEEP INKLING START $(date) ==="
$VENV -m chaos_llm.looped.worker --model $MODELS/thinkingmachines_Inkling-2-Mini --family inkling --dtype bfloat16 --queue scripts/looped/rsweep_inkling_queue.jsonl
echo "=== RSWEEP INKLING DONE $(date) ==="

echo "=== RSWEEP OURO14 START $(date) ==="
~/pyold.sh -m chaos_llm.looped.worker --model $MODELS/ByteDance_Ouro-1.4B --family ouro --dtype float32 --queue scripts/looped/rsweep_ouro14_queue.jsonl
echo "=== RSWEEP OURO14 DONE $(date) ==="

echo "=== RSWEEP HUGINN START $(date) ==="
~/pyold.sh -m chaos_llm.looped.worker --model $MODELS/tomg-group-umd_huginn-0125 --family huginn --dtype float32 --queue scripts/looped/rsweep_huginn_queue.jsonl
echo "=== RSWEEP HUGINN DONE $(date) ==="

echo "=== RSWEEP SENSENOVA START $(date) ==="
$VENV -m chaos_llm.looped.worker --model $MODELS/sensenova_SenseNova-Loop-9B --family sensenova --dtype bfloat16 --queue scripts/looped/rsweep_sensenova_queue.jsonl
echo "=== RSWEEP SENSENOVA DONE $(date) ==="
echo "=== AFTER OURO26 ALL DONE $(date) ==="
