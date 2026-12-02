#!/usr/bin/env bash
# Start the user-space Ollama server detached, with the correct model store.
# Run:  bash run_local/start_local_ollama.sh
set -euo pipefail
export OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_KEEP_ALIVE=2h
pkill -f "ollama serve" 2>/dev/null || true
sleep 1
nohup "$HOME/ollama-dist/ollama/bin/ollama" serve > "$HOME/ollama-dist/serve.log" 2>&1 &
echo "started pid $!"
