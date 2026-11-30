#!/bin/bash
# Generate 128+ directions of T=0 independent autoregressive (argmax) runs
# across all 8 small models + controls on x11 (Tesla T4, 15 GB).
set -u
cd ~/LLM/chaos_llm_2026 || exit 1
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY0=python3
PY=~/LLM/venv_tf/bin/python
PY311=~/LLM/venv311/bin/python

declare -A MODEL PYV DT RL LL KCHUNK NCHUNKS
MODEL[ds15]=~/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B; PYV[ds15]=$PY0;   DT[ds15]=float32; RL[ds15]=0.03; LL[ds15]=7,14,21,27;  KCHUNK[ds15]=64; NCHUNKS[ds15]=2
MODEL[qwen25]=~/LLM/models--Qwen--Qwen2.5-3B-Instruct;               PYV[qwen25]=$PY;    DT[qwen25]=float16; RL[qwen25]=0.03; LL[qwen25]=9,18,27,35; KCHUNK[qwen25]=64; NCHUNKS[qwen25]=2
MODEL[qwen34]=~/LLM/models--Qwen--Qwen3-4B-Instruct-2507;            PYV[qwen34]=$PY;    DT[qwen34]=float16; RL[qwen34]=0.03; LL[qwen34]=9,18,27,35; KCHUNK[qwen34]=48; NCHUNKS[qwen34]=3
MODEL[qwen35]=~/LLM/models--Qwen--Qwen3.5-2B;                        PYV[qwen35]=$PY311; DT[qwen35]=float32; RL[qwen35]=0.03; LL[qwen35]=6,12,18,23; KCHUNK[qwen35]=64; NCHUNKS[qwen35]=2
MODEL[phi]=~/LLM/models--microsoft--Phi-4-mini-instruct;             PYV[phi]=$PY;       DT[phi]=float16; RL[phi]=0.1;  LL[phi]=8,16,24,31;  KCHUNK[phi]=32; NCHUNKS[phi]=4
MODEL[mamba]=~/LLM/models--state-spaces--mamba-130m-hf;              PYV[mamba]=$PY0;    DT[mamba]=float32; RL[mamba]=0.03; LL[mamba]=6,12,18,23; KCHUNK[mamba]=64; NCHUNKS[mamba]=2
MODEL[pythia]=~/LLM/models--EleutherAI--pythia-410m;                 PYV[pythia]=$PY;    DT[pythia]=float32; RL[pythia]=0.1; LL[pythia]=6,12,18,23; KCHUNK[pythia]=64; NCHUNKS[pythia]=2
MODEL[randqwen]=~/LLM/models--randqwen-g1.0;                         PYV[randqwen]=$PY0; DT[randqwen]=float32; RL[randqwen]=0.03; LL[randqwen]=7,14,21,27; KCHUNK[randqwen]=64; NCHUNKS[randqwen]=2

ORDER="ds15 qwen25 qwen34 qwen35 phi mamba pythia randqwen"
STEPS=600

echo "=== ARGMAX X11 START $(date) ==="
for tag in $ORDER; do
  K=${KCHUNK[$tag]}
  N=${NCHUNKS[$tag]}
  for c in $(seq 1 $N); do
    D=results/longloop_argmax/$tag/T0/k$c
    [ -f "$D/softloop.npz" ] && { echo "skip $D"; continue; }
    echo "=== $D K=$K steps=$STEPS $(date) ==="
    ${PYV[$tag]} -m chaos_llm.run_softloop --model "${MODEL[$tag]}" --steps "$STEPS" --temp 1.0 \
      --dirs "$K" --r "${RL[$tag]}" --feedback argmax --save-layers "${LL[$tag]}" \
      --dtype "${DT[$tag]}" --window 4096 --seed $((9100+c)) --prompt @prompts.txt --out "$D" \
      || echo "FAILED $D"
  done
done
echo "=== ARGMAX X11 DONE $(date) ==="
