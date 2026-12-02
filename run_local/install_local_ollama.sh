#!/usr/bin/env bash
# Install Ollama in user space on this RTX 3090 workstation (no sudo, no systemd).
#
# The faculty HPC guide lists a mirror (cdn12.git.ir) for the installer; the official
# ollama.com/install.sh is blocked here (HTTP 403), so the GitHub release archive is
# used and extracted into $HOME. Nothing outside $HOME and the models dir is touched.
#
# Usage: bash run_local/install_local_ollama.sh
set -euo pipefail

DIST_DIR="$HOME/ollama-dist"
INSTALL_DIR="$DIST_DIR/ollama"
ARCHIVE="$DIST_DIR/ollama-linux-amd64.tar.zst"
MODELS_DIR="/data/git/mamintoosi-papers-codes/models/ollama"
PORT="${OLLAMA_LOCAL_PORT:-11434}"

mkdir -p "$DIST_DIR" "$MODELS_DIR"

if [ ! -x "$INSTALL_DIR/bin/ollama" ]; then
    if [ ! -f "$ARCHIVE" ]; then
        echo "missing $ARCHIVE - download it first (see REPORT.md)" >&2
        exit 1
    fi
    echo "extracting $ARCHIVE"
    mkdir -p "$INSTALL_DIR"
    tar --use-compress-program=unzstd -xf "$ARCHIVE" -C "$INSTALL_DIR"
fi

export PATH="$INSTALL_DIR/bin:$PATH"
export OLLAMA_MODELS="$MODELS_DIR"
export OLLAMA_HOST="127.0.0.1:$PORT"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-2h}"

echo "ollama version: $("$INSTALL_DIR/bin/ollama" --version 2>&1 | head -1)"

if ! curl -sS -m 3 "http://127.0.0.1:$PORT/api/version" > /dev/null 2>&1; then
    echo "starting ollama serve on 127.0.0.1:$PORT (models: $MODELS_DIR)"
    setsid nohup "$INSTALL_DIR/bin/ollama" serve < /dev/null > "$DIST_DIR/serve.log" 2>&1 &
    for _ in $(seq 1 30); do
        sleep 2
        if curl -sS -m 3 "http://127.0.0.1:$PORT/api/version" > /dev/null 2>&1; then break; fi
    done
fi

curl -sS -m 10 "http://127.0.0.1:$PORT/api/version"; echo

echo "local models:"
curl -sS -m 10 "http://127.0.0.1:$PORT/api/tags" | python3 -c \
  "import json,sys; d=json.load(sys.stdin); print('  (none)' if not d['models'] else '\n'.join('  '+m['name'] for m in d['models']))"
