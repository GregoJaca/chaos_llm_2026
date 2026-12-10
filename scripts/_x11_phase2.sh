echo "===RP_EXTRACTED SUBDIR COUNTS==="
for d in /u0/grego/LLM/rp_extracted/*/; do
  echo "$(basename "$d"): $(find "$d" -type f -name '*.npz' | wc -l)"
done
echo "===PHASE2 SUMMARY FILES==="
ls -lh /u0/grego/LLM/rp_extracted/*DONE 2>/dev/null
echo "===SOFTLOOP MODELS==="
for d in /u0/grego/LLM/rp_extracted/softloop_existing/*/; do echo "$(basename "$d"): $(ls "$d" | wc -l)"; done
echo "===PAIRED DIRS==="
find /u0/grego/LLM/rp_extracted/paired_ar /u0/grego/LLM/rp_extracted/paired_loop_replay /u0/grego/LLM/rp_extracted/paired_sampling /u0/grego/LLM/rp_extracted/pooling_ensembles -maxdepth 2 -type d 2>/dev/null | head -n 40
echo "===DISK==="
df -h /u0/grego/LLM | tail -n 1
