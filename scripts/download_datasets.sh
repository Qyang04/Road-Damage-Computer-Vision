#!/usr/bin/env bash
# Track A — download the 3 Roboflow datasets and verify counts.
#
# Usage:
#   bash scripts/download_datasets.sh              # A1 only: download + verify
#   bash scripts/download_datasets.sh --full       # + A2 merge + dedup review + A3 split
#   bash scripts/download_datasets.sh --full 4     # same, with a custom dedup threshold
#
# The dedup threshold (default 5) was chosen by reviewing outputs/dedup_review/
# pairs: at 5 the removed images are true duplicates (Hamming 0-4); the spec's
# original 10 wrongly merged distinct road scenes.
#
# Requires ROBOFLOW_API_KEY in the environment or in a .env file at repo root.
set -euo pipefail

DEDUP_THRESHOLD="${2:-5}"

cd "$(dirname "$0")/.."

# Load .env if present (downloader also does this itself via python-dotenv,
# but loading here lets us fail fast with a clear message).
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

if [[ -z "${ROBOFLOW_API_KEY:-}" ]]; then
    echo "ERROR: ROBOFLOW_API_KEY is not set."
    echo "Copy .env.example to .env and fill in your key from"
    echo "https://app.roboflow.com -> Settings -> API Keys (Private API Key)."
    exit 1
fi

echo "=== A1: Downloading datasets (this can take a while) ==="
python -m src.data.downloader

echo
echo "=== Dataset status ==="
python scripts/check_dataset_status.py

if [[ "${1:-}" == "--full" ]]; then
    echo
    echo "=== A2: Merging + deduplicating (phash over every image - slow) ==="
    echo "    dedup threshold: ${DEDUP_THRESHOLD}"
    python -m src.data.merger --threshold "${DEDUP_THRESHOLD}"

    echo
    echo "=== A2b: Dedup review samples (eyeball these!) ==="
    rm -rf outputs/dedup_review
    python scripts/inspect_duplicates.py

    echo
    echo "=== A3: Stratified 70/15/15 split ==="
    python -m src.data.splitter

    echo
    echo "=== Final dataset status ==="
    python scripts/check_dataset_status.py

    echo
    echo "------------------------------------------------------------"
    echo "CP1 HANDOFF CHECKLIST (manual, deliberate steps):"
    echo "  1. Review the status output above: ratios ~70/15/15, class"
    echo "     balance sane, no disk/JSON mismatches."
    echo "  2. Confirm config.yaml -> paths.data_splits points to data/splits"
    echo "  3. Commit data pipeline outputs' metadata (NOT the images —"
    echo "     data/ is gitignored) and push the branch."
    echo "  4. Notify Lui (Track B) and Irene (Track C) to launch training."
    echo "  5. Optional: record the A5 baseline number:"
    echo "         bash scripts/run_baseline_eval.sh"
    echo "------------------------------------------------------------"
fi
