set -e
cd /u0/grego/LLM
rm -rf rp_final
mkdir -p rp_final
echo "Extracting full x11 suite (this holds the 2386 PNGs)..."
tar -xzf rp_suite_x11.tar.gz -C rp_final
mkdir -p rp_final/00_methodology
cp rp_suite_final/00_methodology/* rp_final/00_methodology/ 2>/dev/null || true
echo "===BUILD DONE==="
echo "total PNGs:" $(find rp_final -type f -name "*.png" | wc -l)
for d in rp_final/*/; do echo "$(basename "$d"): $(find "$d" -type f -name '*.png' | wc -l)"; done
du -sh rp_final
