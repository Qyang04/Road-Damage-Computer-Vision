#!/usr/bin/env bash
# Track A — code correctness check: run the full project test suite.
# No real data or API key needed; tests run against fabricated/stub data.
#
# Usage:
#   bash scripts/check_code.sh          # full suite (all tracks)
#   bash scripts/check_code.sh --track-a # only the Track A tests
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--track-a" ]]; then
    python -m pytest \
        tests/test_kaggle_prepare.py \
        tests/test_merge_sources.py \
        tests/test_splitter.py \
        tests/test_coco_to_yolo.py \
        tests/test_preprocessor.py \
        tests/test_traditional_cv.py \
        -v --tb=short
else
    python -m pytest tests/ -v --tb=short
fi
