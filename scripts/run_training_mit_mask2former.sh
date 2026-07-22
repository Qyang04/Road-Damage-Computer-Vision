#!/usr/bin/env bash
set -euo pipefail

# Keep cuBLAS GEMM reproducible where supported. Strict deterministic kernel
# enforcement remains disabled because Mask2Former uses unsupported CUDA ops.
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

cd "$(dirname "$0")/.."

if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN="$PYTHON"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
    PYTHON_BIN=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    echo "Could not find Python. Activate road-damage-m2f or set PYTHON=/path/to/python." >&2
    exit 1
fi

"$PYTHON_BIN" -m src.models.mit_mask2former.training_cli "$@"
