#!/bin/bash
# python with transformers 4.57.6 (for trust_remote_code models written for 4.5x)
export PYTHONPATH=/home/grego/LLM/py_tf4${PYTHONPATH:+:$PYTHONPATH}
exec /home/grego/LLM/venv/bin/python "$@"
