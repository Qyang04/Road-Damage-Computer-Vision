#!/usr/bin/env bash
# Fetch the processed dataset (data/splits/) from Google Drive onto the
# HPC before training. Teammates training here aren't in Colab and have
# no browser for an interactive Google sign-in, so this can't use a
# live drive.mount() the way the Colab notebook does — instead it
# downloads a one-time snapshot from a link-shared Drive file.
#
# Downloads a single splits.zip file, not the raw data/splits/ folder —
# `gdown --folder` throttles/fails partway through on folders with many
# small files (Google Drive's per-file download quota kicks in across
# the whole folder-download session), while a single zip downloads
# reliably as one file. Cell 8 in COLAB_SETUP_GUIDE.md is what produces
# and shares that zip.
#
# One-time setup (SJL does this each time a new dataset is synced): in
# Google Drive, right-click RoadDamageCV/data/splits.zip -> Share ->
# "Anyone with the link" -> Viewer. Send that link to whoever needs it.
#
# Usage:
#   bash scripts/hpc_fetch_dataset.sh <drive_splits_zip_link_or_id>
#
# Re-run this any time SJL re-syncs a newer dataset to Drive — it
# replaces data/splits/ wholesale rather than merging into it, so stale
# files from an older run never linger alongside newer ones.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/hpc_fetch_dataset.sh <drive_splits_zip_link_or_id>"
    echo "Ask SJL for the RoadDamageCV/data/splits.zip share link."
    exit 1
fi

cd "$(dirname "$0")/.."

echo "=== Installing gdown (Google Drive downloader, no browser needed) ==="
python -m pip install --user -q gdown

echo
echo "=== Downloading data/splits.zip from Google Drive ==="
rm -f /tmp/splits.zip
python -m gdown --fuzzy "$1" -O /tmp/splits.zip

echo
echo "=== Unpacking into data/splits ==="
rm -rf data/splits
mkdir -p data/splits
python -m zipfile -e /tmp/splits.zip data/splits
rm -f /tmp/splits.zip

echo
echo "=== Verifying ==="
python scripts/check_dataset_status.py || true

echo
echo "[OK] data/splits is ready. config.yaml -> paths.data_splits already"
echo "     points here, so your training script (Track B's YOLOv11 or"
echo "     Track C's Mask R-CNN) can run directly, no further setup needed."
