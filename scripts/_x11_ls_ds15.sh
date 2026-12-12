ls /u0/grego/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B | head -n 30
echo "---CONFIG---"
python3 - <<'PY'
import json
p='/u0/grego/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/config.json'
try:
    print(json.load(open(p)).get('model_type'))
except Exception as e:
    print('ERR', e)
PY
