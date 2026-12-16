~/LLM/venv/bin/python - <<'EOF'
import transformers, torch
print("transformers", transformers.__version__, "torch", torch.__version__)
for m in ["inkling2_loop", "ouro", "huginn", "recurrent_gemma"]:
    try:
        __import__("transformers.models." + m)
        print(m, "OK")
    except Exception as e:
        print(m, "MISSING", repr(e)[:100])
print(hasattr(transformers, "Inkling2LoopForCausalLM"), hasattr(transformers, "OuroForCausalLM"))
EOF
