set -e
mkdir -p /tmp/rp_engine/chaos_llm/rp /u0/grego/LLM/rp_paper_analysis
touch /tmp/rp_engine/chaos_llm/__init__.py /tmp/rp_engine/chaos_llm/rp/__init__.py
cp /tmp/rp_engine/metrics.py /tmp/rp_engine/chaos_llm/rp/metrics.py 2>/dev/null || true
cp /tmp/rp_engine/rp_broad_rqa.py /tmp/rp_engine/rp_broad_rqa_run.py
cd /tmp/rp_engine
nohup python3 rp_broad_rqa_run.py --workers 8 > /u0/grego/LLM/rp_paper_analysis/broad_rqa.log 2>&1 &
echo "started pid $!"
