#!/bin/bash
# Pull the latest run summaries from the GPU hosts and rebuild the figures.
# Run from the laptop repo:   bash scripts/phase2/refresh_figures.sh
set -e
cd "$(dirname "$0")/../.."

for h in x11 spark; do
  if [ "$h" = x11 ]; then
    R='~/LLM/chaos_llm_2026'; PY=python3
  else
    R='/home/grego/LLM/chaos_llm_2026'; PY=/home/grego/LLM/venv5/bin/python
  fi
  # fold the reference-orbit cosine in and drop the embeddings so the file is small
  ssh "$h" "cd $R && $PY scripts/phase2/ref_cos_direct.py results/phase2_summary/$h.npz"
  scp -q "$h:$R/results/phase2_summary/$h.npz" "$h:$R/results/phase2_summary/$h.json" results/phase2_summary/
done

python analysis_phase2/make_all.py
python analysis_phase2/paper_figs.py
echo "figures rebuilt"
