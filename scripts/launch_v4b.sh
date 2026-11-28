#!/bin/bash
cd ~/LLM/chaos_llm_2026 || exit 1
nohup bash scripts/queue_v4b_x11.sh > results/v4b_x11.log 2>&1 &
echo "started pid $!"
sleep 3
tail -n 3 results/v4b_x11.log 2>/dev/null || true
