echo "===RP_EXTRACTED TREE==="
ls /u0/grego/LLM/rp_extracted 2>/dev/null || echo missing
echo "===TARGET FILES==="
for f in \
 /u0/grego/LLM/rp_extracted/ar_existing/ds15/ar_long_traj4/linguistics_syntax.npz \
 /u0/grego/LLM/rp_extracted/ar_existing/ds15/ar_long4k/p5.npz \
 /u0/grego/LLM/rp_extracted/softloop_existing/ds15/softloop__ds15__T0.1__replay.npz \
 /u0/grego/LLM/rp_extracted/pecs_ds15/interstellar_propulsion_review.npz \
 /u0/grego/LLM/rp_extracted/softloop_existing/ds15/softloop__ds15__T2.0__replay.npz \
 /u0/grego/LLM/rp_extracted/softloop_existing/qwen35/softloop__qwen3_5__T1e-9.npz \
 /u0/grego/LLM/rp_extracted/softloop_existing/mamba130/softloop__mamba130__T1.4__replay.npz \
 /u0/grego/LLM/rp_extracted/softloop_existing/randqwen_g1.0/softloop__randqwen__T2.0__replay.npz ; do
  if [ -f "$f" ]; then echo "OK $(du -h "$f" | cut -f1) $f"; else echo "MISSING $f"; fi
done
echo "===COUNTS==="
find /u0/grego/LLM/rp_extracted -type f -name '*.npz' | wc -l
