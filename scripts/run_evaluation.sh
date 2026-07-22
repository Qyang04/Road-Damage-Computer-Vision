#!/usr/bin/env bash
set -euo pipefail

python -m src.evaluation.maskrcnn_eval "$@"