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
# downloads to staging and replaces data/splits/ only after validation,
# so a failed transfer cannot destroy the currently active snapshot.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/hpc_fetch_dataset.sh <drive_splits_zip_link_or_id>"
    echo "Ask SJL for the RoadDamageCV/data/splits.zip share link."
    exit 1
fi

cd "$(dirname "$0")/.."

echo "=== Checking gdown (Google Drive downloader, no browser needed) ==="
if ! python -c 'import importlib.metadata as m, sys; sys.exit(0 if int(m.version("gdown").split(".", 1)[0]) == 6 else 1)' 2>/dev/null; then
    echo "Installing a supported gdown release into the active environment..."
    python -m pip install -q "gdown>=6,<7"
fi

echo
echo "=== Downloading data/splits.zip from Google Drive ==="
python scripts/fetch_hpc_dataset.py "$1"

echo
echo "=== Verifying ==="
python scripts/check_dataset_status.py

echo
echo "[OK] data/splits is ready. config.yaml -> paths.data_splits already"
echo "     points here, so your training script (Track B's YOLOv11 or"
echo "     Track C's Mask R-CNN) can run directly, no further setup needed."
