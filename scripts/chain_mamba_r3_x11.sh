#!/bin/bash
# Wait for the qwen34 re-run (which holds the whole GPU) and then probe mamba
# at r=3, where onsets should no longer sit at token 0.
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
while pgrep -f 'rerun_qwen34_x11.sh' > /dev/null; do sleep 20; done
exec bash scripts/probe_mamba_r3_x11.sh
