#!/bin/bash
# Huginn FP32 radius calibration: persistent worker, prompt 0, R=4, K=8.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/home/grego/LLM/models/tomg-group-umd_huginn-0125
QUEUE=/home/grego/LLM/chaos_llm_2026/scripts/looped/calib_huginn_fp32.jsonl
~/pyold.sh -m chaos_llm.looped.worker --model $MODEL --family huginn --dtype float32 --queue $QUEUE
echo "=== HUGINN FP32 CALIB DONE $(date) ==="
