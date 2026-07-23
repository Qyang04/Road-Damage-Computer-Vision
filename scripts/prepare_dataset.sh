#!/usr/bin/env bash
# Track A — prepare the merged multi-source road damage dataset.
#
# Sources (all must already be downloaded/organized and placed on
# Drive/local disk — see COLAB_SETUP_GUIDE.md):
#   Kaggle Rome/Sacrofano (Pothole, Manhole)         - data/raw/kaggle_road_damage
#   RDD Dataset 11, Roboflow v2 (Pothole, Alligator  - data/raw/rdd_road_damage
#     Crack, Patch)
#   Pothole-Mix, manually sorted into class folders  - data/raw/pothole_mix
#     (Pothole, Alligator/Longitudinal/Transverse
#     Crack) — optional, skipped if not present
#
# Usage:
#   bash scripts/prepare_dataset.sh              # status check only
#   bash scripts/prepare_dataset.sh --full       # + prepare + merge + split
#   bash scripts/prepare_dataset.sh --full 4     # same, custom dedup threshold
set -euo pipefail

DEDUP_THRESHOLD="${2:-5}"

cd "$(dirname "$0")/.."

echo "=== Dataset status ==="
python scripts/check_dataset_status.py

if [[ "${1:-}" == "--full" ]]; then
    echo
    echo "=== A2a: Kaggle - removing Crack class, attaching segmentation ==="
    python -m src.data.kaggle_prepare

    if [[ -d data/raw/pothole_mix ]]; then
        echo
        echo "=== A2a2: Pothole-Mix - converting per-class masks to COCO polygons ==="
        python -m src.data.pothole_mix_prepare
    fi

    echo
    echo "=== A2b: Merging Kaggle + RDD Dataset 11 + Pothole-Mix (dedup threshold ${DEDUP_THRESHOLD}) ==="
    python -m src.data.merge_sources --threshold "${DEDUP_THRESHOLD}"

    echo
    echo "=== A2c: Dedup review samples (eyeball these!) ==="
    rm -rf outputs/dedup_review
    python scripts/inspect_duplicates.py

    echo
    echo "=== A3: Stratified 70/15/15 split ==="
    python -m src.data.splitter

    echo
    echo "=== A3b: YOLO-seg labels + dataset.yaml for Track B ==="
    python -m src.models.yolov11.training_cli --mode real --prepare-only

    echo
    echo "=== Final dataset status ==="
    python scripts/check_dataset_status.py

    echo
    echo "------------------------------------------------------------"
    echo "CP1 HANDOFF CHECKLIST:"
    echo "  1. Review the status output above: ratios ~70/15/15, class"
    echo "     balance sane, no disk/JSON mismatches."
    echo "  2. Eyeball outputs/dedup_review/ - high-Hamming-distance"
    echo "     pairs should still look like genuine near-duplicates, not"
    echo "     two different scenes. Re-run with --full <threshold> if not."
    echo "  3. Confirm config.yaml classes are the 6-class taxonomy"
    echo "     (Pothole, Manhole, Alligator Crack, Patch, Longitudinal"
    echo "     Crack, Transverse Crack)."
    echo "  4. Point Lui (Track B) and Irene (Track C) at data/splits/ -"
    echo "     data/splits/dataset.yaml + YOLO-seg labels are ready for"
    echo "     Track B; Track C reads data/splits/*/annotations.json"
    echo "     (COCO, with segmentation) directly."
    echo "  5. Optional: record the A5 baseline number:"
    echo "         bash scripts/run_baseline_eval.sh"
    echo "------------------------------------------------------------"
fi
