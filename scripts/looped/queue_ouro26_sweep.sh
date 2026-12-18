#!/bin/bash
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== OURO26 SWEEP START $(date) ==="
~/pyold.sh -m chaos_llm.looped.worker --model /home/grego/LLM/models/ByteDance_Ouro-2.6B --family ouro --dtype float32 --queue /home/grego/LLM/chaos_llm_2026/scripts/looped/sweep_ouro26_queue.jsonl
echo "=== OURO26 SWEEP DONE $(date) ==="
