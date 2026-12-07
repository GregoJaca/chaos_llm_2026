#!/bin/bash
# Wait for the current phase-2 queue to exit, let the GPU drain, then run the
# spark follow-up (long-horizon chunks for DeepSeek-14B + teacher-forced
# replacement for the two hybrid models).
set -u
PID=${1:-}
cd /home/grego/LLM/chaos_llm_2026 || exit 1
LOG=results/followup_spark.log
echo "=== FOLLOWUP WAITER START $(date) waiting for pid=$PID ===" >> "$LOG"
if [ -n "$PID" ]; then
  while kill -0 "$PID" 2>/dev/null; do sleep 60; done
fi
echo "queue gone, draining $(date +%F' '%T)" >> "$LOG"
sleep 120
bash scripts/phase2/followup_spark.sh >> "$LOG" 2>&1
echo "=== FOLLOWUP WAITER EXIT $(date) ===" >> "$LOG"
