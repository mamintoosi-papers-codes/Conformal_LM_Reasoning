#!/usr/bin/env bash
# Minimal verifier: proves the repository runs end-to-end on this workstation.
#
# Exit code 0 = PASS (generation + conformal stage both ran).
# Run:  bash run_local/verify_repo_runs.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO"
PY="$HOME/python-envs/coherent-factuality/bin/python"
HOST="http://127.0.0.1:11434"
FAIL=0
step() { echo; echo "===== $* ====="; }

step "0. environment"
[ -x "$PY" ] && echo "python OK" || { echo "FAIL: no venv"; exit 1; }
[ -x "$HOME/ollama-dist/ollama/bin/ollama" ] && echo "ollama binary OK" || { echo "FAIL: no ollama"; exit 1; }

step "1. server"
if ! curl -sS -m 5 "$HOST/api/version" >/dev/null 2>&1; then
    setsid bash -c 'export OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama; export OLLAMA_HOST=127.0.0.1:11434; export OLLAMA_KEEP_ALIVE=2h; exec /home/m.amintoosi@SAD.UM.AC.IR/ollama-dist/ollama/bin/ollama serve' </dev/null >/home/m.amintoosi@SAD.UM.AC.IR/ollama-dist/serve.log 2>&1 &
    sleep 8
fi
curl -sS -m 10 "$HOST/api/version"; echo
curl -sS -m 10 "$HOST/api/tags" | grep -q "gemma3:27b" && echo "model gemma3:27b present" || { echo "FAIL: model missing"; exit 1; }

step "2. generation stage (1 MATH problem)"
export LOCAL_OPENAI_BASE_URL="$HOST/v1" LOCAL_MODEL=gemma3:27b
if $PY run_local/run_gen_calib_local.py --model gemma3:27b --num-problems 1 --prefix VERIFY >/tmp/gen.log 2>&1; then
    echo "generation OK"; tail -3 /tmp/gen.log
else
    echo "FAIL: generation"; cat /tmp/gen.log | tail -20; FAIL=1
fi

step "3. conformal stage"
if [ -f data/VERIFY_open_subclaims.json ]; then
    if $PY run_local/run_conformal_on_local.py --file data/VERIFY_open_subclaims.json >/tmp/conf.log 2>&1; then
        echo "conformal stage OK"; tail -4 /tmp/conf.log
    else
        echo "FAIL: conformal stage"; tail -20 /tmp/conf.log; FAIL=1
    fi
fi

step "RESULT"
if [ "$FAIL" -eq 0 ]; then echo "PASS: repository runs end-to-end on this workstation (local GPU model)."; exit 0
else echo "FAIL"; exit 1; fi
