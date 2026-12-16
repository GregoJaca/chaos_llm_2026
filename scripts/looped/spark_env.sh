#!/bin/bash
source ~/LLM/venv/bin/activate
python -V
pip config list 2>/dev/null
pip list 2>/dev/null | grep -iE "torch|transformers|accelerate|numpy|scipy|matplotlib|safetensors|tokenizers|huggingface|modelopt|flash|triton|bitsandbytes" 
echo "--- models dir"
ls -la ~/LLM/models
echo "--- free"
free -g | head -2
df -h ~ | tail -1
