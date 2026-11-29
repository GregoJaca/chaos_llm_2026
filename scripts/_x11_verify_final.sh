echo "===README IN TAR==="
tar -tzf /u0/grego/LLM/recurrence_plots_final.tar.gz | grep -E 'README\.md|methodology_summary\.json|rp_catalog\.json' | head -n 20
echo "===FINAL DIR TOP==="
ls -la /u0/grego/LLM/rp_final | head -n 20
