#!/bin/bash
# Wait for post_ouro26.sh to finish, then run the Ouro-2.6B R-sweep.
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=/home/grego/LLM/chaos_llm_2026/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -q 'AFTER OURO26 ALL DONE' /home/grego/LLM/looped_runs/post_ouro26.log 2>/dev/null; do
  sleep 10
done
echo "=== RSWEEP OURO26 START $(date) ==="
~/pyold.sh -m chaos_llm.looped.worker --model /home/grego/LLM/models/ByteDance_Ouro-2.6B --family ouro --dtype float32 --queue scripts/looped/rsweep_ouro26_queue.jsonl
echo "=== RSWEEP OURO26 DONE $(date) ==="
