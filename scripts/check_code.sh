#!/usr/bin/env bash
# Track A — code correctness check: run the full project test suite.
# No real data or API key needed; tests run against fabricated/stub data.
#
# Usage:
#   bash scripts/check_code.sh          # full suite (all tracks)
#   bash scripts/check_code.sh --track-a # only the Track A tests
#   bash scripts/check_code.sh --track-b # only the Track B YOLOv11 tests/checks
set -euo pipefail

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
    echo "Could not find Python. Activate .venv or set PYTHON=/path/to/python." >&2
    exit 1
fi

if [[ "${1:-}" == "--track-a" ]]; then
    "$PYTHON_BIN" -m pytest \
        tests/test_kaggle_prepare.py \
        tests/test_merge_sources.py \
        tests/test_splitter.py \
        tests/test_coco_to_yolo.py \
        tests/test_stage_b_mask_audit.py \
        tests/test_preprocessor.py \
        tests/test_traditional_cv.py \
        -v --tb=short
elif [[ "${1:-}" == "--track-b" ]]; then
    "$PYTHON_BIN" -m pytest \
        tests/test_coco_to_yolo.py \
        tests/test_yolov11_training_cli.py \
        tests/test_yolov11_trainer.py \
        tests/test_yolov11_predictor.py \
        tests/test_yolov11_spot_check.py \
        tests/test_check_yolo_dataset.py \
        tests/test_check_yolov11_run.py \
        tests/test_track_b_status.py \
        -v --tb=short
else
    "$PYTHON_BIN" -m pytest tests/ -v --tb=short
fi
