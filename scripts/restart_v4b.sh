#!/bin/bash
# kill the broken v4 campaign and restart the fixed one
cd ~/LLM/chaos_llm_2026 || exit 1
pkill -f queue_v4b_x11.sh
pkill -f queue_v4_x11.sh
sleep 2
pkill -9 -f run_softloop
pkill -9 -f run_topk
sleep 3
rm -rf results/longloop_v4
mv -f results/v4b_x11.log results/v4b_x11.broken.log 2>/dev/null
nohup bash scripts/queue_v4b_x11.sh > results/v4b_x11.log 2>&1 &
echo "restarted pid $!"
sleep 20
tail -n 4 results/v4b_x11.log
pgrep -af run_topk | head -2
