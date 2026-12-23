#!/bin/bash
set -u
cd /u0/grego/LLM/chaos_llm_2026 || exit 1
LOG=/u0/grego/LLM/looped_runs_x11/deep_extension_master.log
OUT=/u0/grego/LLM/looped_runs_x11/deep_campaign_analysis
DEADLINE=1798304436
while true; do
  if grep -q 'X11 EXTENSION ALL QUEUES DONE' "$LOG" 2>/dev/null; then break; fi
  if [ "$(date +%s)" -ge "$((DEADLINE + 10800))" ]; then break; fi
  sleep 300
done
/u0/grego/LLM/venv_tf/bin/python scripts/looped/deep_campaign_analysis.py \
  --root /home/grego/LLM/looped_runs_x11/deep_campaign --out "$OUT" \
  > /u0/grego/LLM/looped_runs_x11/deep_campaign_analysis.log 2>&1
status=$?
if [ "$status" -eq 0 ]; then
  tar -czf /home/grego/deep_campaign_analysis_x11.tar.gz -C "$OUT" .
fi
exit "$status"
