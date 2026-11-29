echo "===RP_SUITE_FINAL PNG COUNT==="
find /u0/grego/LLM/rp_suite_final -type f -name "*.png" 2>/dev/null | wc -l
echo "===PER-DIR==="
for d in /u0/grego/LLM/rp_suite_final/*/; do
  n=$(find "$d" -type f -name "*.png" 2>/dev/null | wc -l)
  echo "$(basename "$d"): $n"
done
echo "===DONE MARKERS==="
ls -la /u0/grego/LLM/rp_extracted/*DONE 2>/dev/null || echo none
echo "===EXTRACT LOG TAIL==="
tail -n 15 /u0/grego/LLM/rp_extracted/extract.log 2>/dev/null || echo no-log
echo "===TARS==="
ls -lh /u0/grego/LLM/*.tar.gz 2>/dev/null || echo no-tars
echo "===NPZ/CACHE COUNT==="
find /u0/grego/LLM/rp_suite_final -type f \( -name "*.npz" -o -name "*.csv" -o -name "*.json" \) 2>/dev/null | wc -l
