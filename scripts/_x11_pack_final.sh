set -e
cd /u0/grego/LLM
rm -f recurrence_plots_final.tar.gz
tar -czf recurrence_plots_final.tar.gz rp_final
ls -lh recurrence_plots_final.tar.gz
echo "===FINAL TAR CONTENTS (top)==="
tar -tzf recurrence_plots_final.tar.gz | head -n 12
echo "===PNG COUNT IN TAR==="
tar -tzf recurrence_plots_final.tar.gz | grep -c '\.png$'
echo "===CHECKSUM==="
md5sum recurrence_plots_final.tar.gz
