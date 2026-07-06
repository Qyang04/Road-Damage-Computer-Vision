#!/usr/bin/env bash
set -euo pipefail

python -m src.models.yolov11.training_cli "$@"
