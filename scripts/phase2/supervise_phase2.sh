#!/bin/bash
# Crash-safe launcher for phase 2.  Waits for the running rsweep queue to
# finish, waits for the GPU to drain, then runs the phase-2 queue.  If the
# queue exits without printing DONE, it restarts it (completed runs are
# skipped), up to 20 attempts.
#
# Usage: bash scripts/phase2/supervise_phase2.sh x11|spark
set -u
HOST=${1:-}
case "$HOST" in
  x11)  cd ~/LLM/chaos_llm_2026 || exit 1; RS=queue_rsweep_x11.sh;  Q=scripts/phase2/queue_phase2_x11.sh;  DONE='PHASE2 X11 DONE' ;;
  spark) cd /home/grego/LLM/chaos_llm_2026 || exit 1; RS=queue_rsweep_spark.sh; Q=scripts/phase2/queue_phase2_spark.sh; DONE='PHASE2 SPARK DONE' ;;
  *) echo "usage: $0 x11|spark"; exit 2 ;;
esac

LOCK=/tmp/phase2_${HOST}.lock
exec 9>"$LOCK"
flock -n 9 || { echo "phase2 ${HOST} already supervised"; exit 0; }

LOG=results/phase2_${HOST}.log
mkdir -p results
echo "=== PHASE2 ${HOST} SUPERVISOR START $(date) ===" >> "$LOG"

# 1. Wait for the rsweep queue process to disappear (max 24 h).
for i in $(seq 1 1440); do
  if ! pgrep -fx "bash scripts/$RS" >/dev/null; then break; fi
  [ $((i % 30)) -eq 1 ] && echo "waiting for $RS $(date +%F' '%T)" >> "$LOG"
  sleep 60
done
pgrep -fx "bash scripts/$RS" >/dev/null && echo "WARNING: $RS still alive after 24h" >> "$LOG"
echo "rsweep gone, draining GPU $(date +%F' '%T)" >> "$LOG"

# 2. Wait for GPU memory to drain (x11 T4); spark reports N/A, so just sleep.
if [ "$HOST" = x11 ]; then
  for i in $(seq 1 120); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -z "$used" ] && used=0
    [ "$used" -lt 2000 ] && break
    echo "draining used=${used}MiB $(date +%T)" >> "$LOG"
    sleep 30
  done
else
  sleep 90
fi

# 3. Run, restarting after a crash, until the queue prints DONE.
for attempt in $(seq 1 20); do
  echo "=== PHASE2 ${HOST} SUPERVISOR attempt $attempt $(date +%F' '%T) ===" >> "$LOG"
  bash "$Q" >> "$LOG" 2>&1
  rc=$?
  if grep -q "$DONE" "$LOG"; then
    echo "=== PHASE2 ${HOST} SUPERVISOR saw DONE rc=$rc $(date +%F' '%T) ===" >> "$LOG"
    break
  fi
  echo "=== PHASE2 ${HOST} SUPERVISOR restart (rc=$rc) $(date +%F' '%T) ===" >> "$LOG"
  if [ "$HOST" = x11 ]; then
    sleep 120
  else
    sleep 60
  fi
done

echo "=== PHASE2 ${HOST} SUPERVISOR EXIT $(date) ===" >> "$LOG"
