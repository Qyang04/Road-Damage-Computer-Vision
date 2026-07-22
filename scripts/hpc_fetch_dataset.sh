#!/usr/bin/env bash
# Fetch the processed dataset (data/splits/) from Google Drive onto the
# HPC before training. Teammates training here aren't in Colab and have
# no browser for an interactive Google sign-in, so this can't use a
# live drive.mount() the way the Colab notebook does — instead it
# downloads a one-time snapshot from a link-shared Drive folder.
#
# One-time setup (SJL does this once): in Google Drive, right-click
# RoadDamageCV/data/splits -> Share -> "Anyone with the link" -> Viewer.
# Send that link to whoever needs it.
#
# Usage:
#   bash scripts/hpc_fetch_dataset.sh <drive_splits_folder_link_or_id>
#
# Re-run this any time SJL re-syncs a newer dataset to Drive — it
# replaces data/splits/ wholesale rather than merging into it, so stale
# files from an older run never linger alongside newer ones.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/hpc_fetch_dataset.sh <drive_splits_folder_link_or_id>"
    echo "Ask SJL for the RoadDamageCV/data/splits share link."
    exit 1
fi

cd "$(dirname "$0")/.."

echo "=== Installing gdown (Google Drive downloader, no browser needed) ==="
python -m pip install --user -q gdown

echo
echo "=== Downloading data/splits from Google Drive ==="
rm -rf data/splits
python -m gdown --folder "$1" -O data/splits --remaining-ok

echo
echo "=== Verifying ==="
python scripts/check_dataset_status.py || true

echo
echo "[OK] data/splits is ready. config.yaml -> paths.data_splits already"
echo "     points here, so your training script (Track B's YOLOv11 or"
echo "     Track C's Mask R-CNN) can run directly, no further setup needed."
