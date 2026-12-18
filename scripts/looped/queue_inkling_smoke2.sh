#!/bin/bash
# Inkling-2-Mini bf16 smoke through persistent worker.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/home/grego/LLM/models/thinkingmachines_Inkling-2-Mini
QUEUE=/home/grego/LLM/chaos_llm_2026/scripts/looped/smoke_inkling_queue2.jsonl
/home/grego/LLM/venv/bin/python -m chaos_llm.looped.worker --model $MODEL --family inkling --dtype bfloat16 --queue $QUEUE
echo "=== INKLING SMOKE DONE $(date) ==="
