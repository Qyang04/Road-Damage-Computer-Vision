#!/usr/bin/env bash
set -euo pipefail

python -m src.models.maskrcnn.training_cli "$@"
