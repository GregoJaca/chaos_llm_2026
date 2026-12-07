#!/bin/bash
# Wait for the phase-2 follow-up to exit, then run the extra spark queue.
set -u
PID=${1:-}
cd /home/grego/LLM/chaos_llm_2026 || exit 1
LOG=results/extra_spark.log
echo "=== EXTRA WAITER START $(date) waiting for pid=$PID ===" >> "$LOG"
if [ -n "$PID" ]; then
  while kill -0 "$PID" 2>/dev/null; do sleep 60; done
fi
echo "previous work gone, draining $(date +%F' '%T)" >> "$LOG"
sleep 120
bash scripts/phase2/run_extra.sh scripts/phase2/queue_extra_spark.sh 3 >> "$LOG" 2>&1
echo "=== EXTRA WAITER EXIT $(date) ===" >> "$LOG"
