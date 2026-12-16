#!/bin/bash
# quick probe of the python stack on a remote machine
cd ~/LLM/chaos_llm_2026 2>/dev/null || cd ~/chaos_llm_2026
echo "PWD=$(pwd)"
echo "--- git"
git status --short | head -20
git log --oneline -3
echo "--- python"
if [ -x ~/LLM/venv/bin/python ]; then PY=~/LLM/venv/bin/python; else PY=~/LLM/venv311/bin/python; fi
echo "PY=$PY"
$PY - <<'EOF'
import importlib, transformers, torch
print("transformers", transformers.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available())
for m in ["inkling2_loop", "ouro", "huginn", "recurrent_gemma"]:
    try:
        importlib.import_module("transformers.models." + m)
        print(m, "OK")
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
print("Inkling2LoopForCausalLM", hasattr(transformers, "Inkling2LoopForCausalLM"))
EOF
