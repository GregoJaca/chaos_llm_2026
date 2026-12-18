#!/bin/bash
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/home/grego/LLM/models/sensenova_SenseNova-Loop-9B
QUEUE=/home/grego/LLM/chaos_llm_2026/scripts/looped/sweep_sensenova_queue.jsonl
/home/grego/LLM/venv/bin/python -m chaos_llm.looped.worker --model $MODEL --family sensenova --dtype bfloat16 --queue $QUEUE
echo "=== SENSENOVA SWEEP DONE $(date) ==="
