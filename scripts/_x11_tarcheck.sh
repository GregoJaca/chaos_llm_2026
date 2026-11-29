echo "===BIG TAR PNG COUNT==="
tar -tzf /u0/grego/LLM/rp_suite_x11.tar.gz 2>/dev/null | grep -c '\.png$'
echo "===BIG TAR TOP DIRS==="
tar -tzf /u0/grego/LLM/rp_suite_x11.tar.gz 2>/dev/null | sed 's#^[^/]*/##' | cut -d/ -f1 | sort | uniq -c
echo "===BIG TAR SAMPLE==="
tar -tzf /u0/grego/LLM/rp_suite_x11.tar.gz 2>/dev/null | head -n 20
echo "===FINAL DIR TOTAL PNG==="
find /u0/grego/LLM/rp_suite_final -type f -name "*.png" | wc -l
