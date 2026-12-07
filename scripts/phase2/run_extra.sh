#!/bin/bash
# Run a queue up to N passes.  Completed jobs are skipped, so a later pass only
# retries the jobs that failed.
set -u
Q=$1
N=${2:-3}
for i in $(seq 1 "$N"); do
  echo "=== EXTRA PASS $i $(date) ==="
  bash "$Q"
done
echo "=== EXTRA RUNNER DONE $(date) ==="
