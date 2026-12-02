#!/usr/bin/env bash
set -euo pipefail
cd /data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run
export OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama
export OLLAMA_HOST=127.0.0.1:11434
export LOCAL_OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export LOCAL_MODEL=gemma3:27b
PY=$HOME/python-envs/coherent-factuality/bin/python
exec $PY run_local/run_gen_calib_local.py --model gemma3:27b --num-problems 50 --chunk-size 5 --prefix MATH_local
