#!/bin/bash
# Wait for the SenseNova sweep worker, then run Inkling-2-Mini and Ouro-2.6B sweeps sequentially.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f 'looped.worker.*SenseNova-Loop-9B' > /dev/null; do
  sleep 5
done
echo "=== INKLING SWEEP START $(date) ==="
/home/grego/LLM/venv/bin/python -m chaos_llm.looped.worker --model /home/grego/LLM/models/thinkingmachines_Inkling-2-Mini --family inkling --dtype bfloat16 --queue /home/grego/LLM/chaos_llm_2026/scripts/looped/sweep_inkling_queue.jsonl
echo "=== INKLING SWEEP DONE $(date) ==="
/home/grego/LLM/venv/bin/python -m chaos_llm.looped.worker --model /home/grego/LLM/models/ByteDance_Ouro-2.6B --family ouro --dtype float32 --queue /home/grego/LLM/chaos_llm_2026/scripts/looped/sweep_ouro26_queue.jsonl
echo "=== OURO26 SWEEP DONE $(date) ==="
