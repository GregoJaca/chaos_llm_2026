#!/bin/bash
set -u
cd /home/grego/LLM/chaos_llm_2026 || exit 1
LOG=/home/grego/LLM/looped_runs/deep_extension_master.log
OUT=/home/grego/LLM/looped_runs/deep_campaign_analysis
DEADLINE=1798304436
while true; do
  if grep -q 'EXTENSION ALL QUEUES DONE' "$LOG" 2>/dev/null; then break; fi
  if [ "$(date +%s)" -ge "$((DEADLINE + 10800))" ]; then break; fi
  sleep 300
done
/home/grego/LLM/venv/bin/python scripts/looped/deep_campaign_analysis.py \
  --root /home/grego/LLM/looped_runs/deep_campaign --out "$OUT" \
  > /home/grego/LLM/looped_runs/deep_campaign_analysis.log 2>&1
status=$?
if [ "$status" -eq 0 ]; then
  tar -czf /home/grego/deep_campaign_analysis.tar.gz -C "$OUT" .
fi
exit "$status"
