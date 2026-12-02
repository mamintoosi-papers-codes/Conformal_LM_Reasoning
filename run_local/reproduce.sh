#!/usr/bin/env bash
# Reproduce the successful executions of the official implementation of
# "Conformal Language Model Reasoning with Coherent Factuality" (ICLR 2025).
#
# No repository source file is modified. All generated files land in data/, out/,
# logs/ of this working copy; the run_local/ scripts only call the repository's
# own functions.
#
# Usage:
#   bash run_local/reproduce.sh            # model-free stages + local-model smoke test
#   bash run_local/reproduce.sh --no-model # model-free stages only
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="$HOME/python-envs/coherent-factuality/bin/python"
BASE_URL="${LOCAL_OPENAI_BASE_URL:-http://172.21.129.16:11434/v1}"
MODEL="${LOCAL_MODEL:-gemma3:27b}"
mkdir -p logs

echo "== 0. environment =="
"$PY" -V
"$PY" -c "import openai, together, datasets, numpy, scipy, matplotlib; print('deps OK')"

echo
echo "== 1. paper's statistics stage on the authors' MATH annotations =="
# validate.py reads data/<filename>; the authors' annotations live in data/archive/annotated/.
cp -u data/archive/annotated/MATH_annotations.json data/MATH_annotations.json
echo "MATH_annotations.json" | "$PY" -m src.validate | tee logs/validate_MATH_annotations.log
echo "-> out/calib_plot.png, out/valid_plot.png"

echo
echo "== 2. numeric content of those figures =="
"$PY" run_local/report_validate_numbers.py data/MATH_annotations.json \
    | tee logs/validate_numbers.log

if [ "${1:-}" = "--no-model" ]; then
    echo "skipping model-dependent stages (--no-model)"
    exit 0
fi

echo
echo "== 3. generation stage with a local OpenAI-compatible model =="
echo "   model=$MODEL endpoint=$BASE_URL (execution adaptation, not the paper's 70B model)"
"$PY" run_local/run_gen_calib_local.py --model "$MODEL" --num-problems 1 \
    --prefix MATH_local | tee "logs/gen_calib_local_${MODEL//:/_}.log"

echo
echo "== 4. conformal stages on the generated (unannotated) data =="
"$PY" run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json | tee logs/conformal_on_local.log

echo
echo "done. outputs: out/, data/*_subclaims.json, logs/"
