#!/bin/bash
# Rotation angles for the x11 models, run after queue_missing_x11.sh exits.
set -u
PID=${1:-}
cd ~/LLM/chaos_llm_2026 || exit 1
LOG=results/nonnorm_x11.log
echo "=== NONNORM WAITER START $(date) pid=$PID ===" >> "$LOG"
if [ -n "$PID" ]; then while kill -0 "$PID" 2>/dev/null; do sleep 60; done; fi
sleep 60
export PYTHONPATH=src
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python
declare -A MODEL PYV
MODEL[qwen25]=~/LLM/models--Qwen--Qwen2.5-3B-Instruct;    PYV[qwen25]=$PY
MODEL[qwen34]=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507; PYV[qwen34]=$PY
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;             PYV[qwen35]=$PY311
MODEL[phi]=~/LLM/models--microsoft--Phi-4-mini-instruct;  PYV[phi]=$PY
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;   PYV[mamba]=$PY0
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;      PYV[pythia]=$PY0
for tag in qwen25 qwen34 qwen35 phi mamba pythia; do
  out="results/nonnorm/${tag}_w4096"
  [ -f "$out/nonnorm.npz" ] && { echo "skip $out" >> "$LOG"; continue; }
  echo "=== nonnorm $tag $(date +%F' '%T) ===" >> "$LOG"
  timeout 21600 ${PYV[$tag]} scripts/phase2/run_nonnorm_compat.py --model "${MODEL[$tag]}" \
    --run "results/long2/$tag/p1/TF" --tokens 16,50,123,143,200 --out "$out" >> "$LOG" 2>&1 \
    && echo "ok $out $(date +%F' '%T)" >> "$LOG" || echo "FAILED $out $(date +%F' '%T)" >> "$LOG"
done
echo "=== NONNORM WAITER EXIT $(date) ===" >> "$LOG"
