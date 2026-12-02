#!/usr/bin/env bash
# End-to-end local pipeline on the RTX 3090 with the copied gemma3:27b model.
#
# Starts the user-space Ollama server, verifies the copied model is visible, runs a
# smoke test through the repository's own functions, then runs the repository's
# generation stage (src/helpers/get_subs_scores.generate_data) against that model.
#
# Nothing in the repository source is modified.
#
# Environment knobs:
#   NUM_PROBLEMS=1     how many MATH problems to generate (50 = the paper's set)
#   CHUNK_SIZE=5       problems per resumable part file (0 = single pass)
#   LOCAL_MODEL=gemma3:27b
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="$HOME/python-envs/coherent-factuality/bin/python"
DIST="$HOME/ollama-dist/ollama"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/data/git/mamintoosi-papers-codes/models/ollama}"
export OLLAMA_HOST="127.0.0.1:${OLLAMA_LOCAL_PORT:-11434}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-2h}"
export LOCAL_OPENAI_BASE_URL="http://$OLLAMA_HOST/v1"
export LOCAL_MODEL="${LOCAL_MODEL:-gemma3:27b}"
mkdir -p logs

echo "== 1. server =="
if ! curl -sS -m 3 "http://$OLLAMA_HOST/api/version" > /dev/null 2>&1; then
    setsid nohup "$DIST/bin/ollama" serve < /dev/null > "$HOME/ollama-dist/serve.log" 2>&1 &
    for _ in $(seq 1 30); do sleep 2; curl -sS -m 3 "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1 && break; done
fi
curl -sS -m 10 "http://$OLLAMA_HOST/api/version"; echo

echo
echo "== 2. model =="
"$DIST/bin/ollama" list
if ! "$DIST/bin/ollama" list | grep -q "${LOCAL_MODEL%%:*}"; then
    echo "model $LOCAL_MODEL missing in $OLLAMA_MODELS" >&2
    exit 1
fi

echo
echo "== 3. smoke test (repository functions on the local model) =="
"$PY" run_local/smoke_local_model.py 2>&1 | tee logs/smoke_local_model.log
curl -sS -m 10 "http://$OLLAMA_HOST/api/ps"; echo

echo
echo "== 4. generation stage =="
"$PY" run_local/run_gen_calib_local.py \
    --model "$LOCAL_MODEL" \
    --num-problems "${NUM_PROBLEMS:-1}" \
    --chunk-size "${CHUNK_SIZE:-0}" \
    --prefix "${PREFIX:-MATH_local}" 2>&1 | tee "logs/gen_calib_local_${LOCAL_MODEL//:/_}.log"

echo
echo "done. output: data/${PREFIX:-MATH_local}_open_subclaims.json"
echo "next (needs a human, README steps 2-3): annotate manual_annotation, then run"
echo "  $PY run_local/run_conformal_on_local.py --file data/${PREFIX:-MATH_local}_open_subclaims.json --add-scores"
