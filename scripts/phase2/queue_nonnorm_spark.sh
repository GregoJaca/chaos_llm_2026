#!/bin/bash
# Retry the Qwen3.5-9B rotation angles after the depth queue exits, now with the
# JVP-only fallback for layers whose VJP is broken by in-place ops.
set -u
PID=${1:-}
cd /home/grego/LLM/chaos_llm_2026 || exit 1
LOG=results/nonnorm_spark.log
echo "=== NONNORM SPARK WAITER START $(date) pid=$PID ===" >> "$LOG"
if [ -n "$PID" ]; then while kill -0 "$PID" 2>/dev/null; do sleep 60; done; fi
sleep 60
out=results/nonnorm/qwen35_9b_w4096
if [ ! -f "$out/nonnorm.npz" ]; then
  /home/grego/LLM/venv5/bin/python scripts/phase2/run_nonnorm_compat.py \
    --model /home/grego/LLM/models/Qwen3.5-9B --dtype float16 \
    --run results/long2/qwen35_9b/p1/TF --tokens 16,50,123,143,200 --out "$out" >> "$LOG" 2>&1 \
    && echo "ok $out $(date +%F' '%T)" >> "$LOG" || echo "FAILED $out $(date +%F' '%T)" >> "$LOG"
fi
echo "=== NONNORM SPARK WAITER EXIT $(date) ===" >> "$LOG"
