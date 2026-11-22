#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/launch_d4_public_candidates.sh /path/to/D4/X_val.mat /path/to/new-results-dir" >&2
  exit 2
fi
DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_INPUT="$1"
RESULTS_DIR="$2"
PYTHON_BIN="${PYTHON_BIN:-python}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
# An existing directory could belong to a previous run; require a fresh one.
mkdir "$RESULTS_DIR"
for MODEL_NAME in rope heter; do
  "$PYTHON_BIN" "$DEPLOY_ROOT/scripts/evaluate_d4_public_candidate.py" \
    --model "$MODEL_NAME" --mode smoke --device cuda \
    --input "$DEPLOY_ROOT/data/validation-smoke.npz" \
    --output "$RESULTS_DIR/$MODEL_NAME-smoke.json" \
    > "$RESULTS_DIR/$MODEL_NAME-smoke.log" 2>&1
done
for MODEL_NAME in rope heter; do
  "$PYTHON_BIN" "$DEPLOY_ROOT/scripts/evaluate_d4_public_candidate.py" \
    --model "$MODEL_NAME" --mode full --device cuda --input "$TEST_INPUT" \
    --output "$RESULTS_DIR/$MODEL_NAME-full.json" \
    > "$RESULTS_DIR/$MODEL_NAME-full.log" 2>&1
done
"$PYTHON_BIN" "$DEPLOY_ROOT/scripts/summarize_d4_public_candidates.py" --results-dir "$RESULTS_DIR"
