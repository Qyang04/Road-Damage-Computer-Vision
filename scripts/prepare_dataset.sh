#!/usr/bin/env bash
# Track A — prepare the Kaggle road damage dataset (post-pivot).
#
# Assumes the Kaggle dataset has already been downloaded manually and
# placed at data/raw/kaggle_road_damage/ (locally, on the HPC, or under
# Google Drive when run from a Colab cell with `!bash ...`).
# See COLAB_SETUP_GUIDE.md for the Drive folder layout.
#
# Usage:
#   bash scripts/prepare_dataset.sh          # A1 status check only
#   bash scripts/prepare_dataset.sh --full   # + remove Crack class + split
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Dataset status ==="
python scripts/check_dataset_status.py

if [[ "${1:-}" == "--full" ]]; then
    echo
    echo "=== A2: Removing Crack class, remapping Pothole/Manhole ==="
    python -m src.data.kaggle_prepare

    echo
    echo "=== A3: Stratified 70/15/15 split ==="
    python -m src.data.splitter

    echo
    echo "=== Final dataset status ==="
    python scripts/check_dataset_status.py

    echo
    echo "------------------------------------------------------------"
    echo "CP1 HANDOFF CHECKLIST:"
    echo "  1. Review the status output above: ratios ~70/15/15, class"
    echo "     balance sane, no disk/JSON mismatches."
    echo "  2. Confirm config.yaml classes are now {0: Pothole, 1: Manhole}."
    echo "  3. Point Lui (Track B) and Irene (Track C) at data/splits/."
    echo "  4. Optional: record the A5 baseline number:"
    echo "         bash scripts/run_baseline_eval.sh"
    echo "------------------------------------------------------------"
fi
