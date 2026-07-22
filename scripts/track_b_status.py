"""Report the current Track B YOLOv11 progress gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_yolo_dataset import IMAGE_SUFFIXES, validate_yolo_dataset  # noqa: E402
from scripts.check_yolov11_run import validate_yolov11_run  # noqa: E402


SPLITS = ("train", "val", "test")
DEFAULT_SPLITS_DIR = "data/splits"
DEFAULT_DATASET_YAML = "data/splits/dataset.yaml"
DEFAULT_RUN_DIR = "runs/yolov11/road_damage_seg"
DEFAULT_SPOT_CHECK_DIR = "outputs/yolov11_spot_check"
EXPECTED_REAL_EPOCHS = 50


def collect_track_b_status(
    *,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    dataset_yaml: str | Path = DEFAULT_DATASET_YAML,
    run_dir: str | Path = DEFAULT_RUN_DIR,
    spot_check_dir: str | Path = DEFAULT_SPOT_CHECK_DIR,
    expected_epochs: int = EXPECTED_REAL_EPOCHS,
) -> dict[str, Any]:
    """Collect read-only status for Track B gates B1-B5."""

    return {
        "cp1_coco_splits": _cp1_split_status(Path(splits_dir)),
        "b1_yolo_dataset": _yolo_dataset_status(Path(dataset_yaml)),
        "b4_training_run": _training_run_status(Path(run_dir), expected_epochs),
        "b5_spot_check": _spot_check_status(Path(spot_check_dir)),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    status = collect_track_b_status(
        splits_dir=args.splits_dir,
        dataset_yaml=args.dataset_yaml,
        run_dir=args.run_dir,
        spot_check_dir=args.spot_check_dir,
        expected_epochs=args.expected_epochs,
    )
    _print_status(status)
    return 0


def _cp1_split_status(splits_dir: Path) -> dict[str, Any]:
    missing: list[str] = []
    counts: dict[str, int] = {}
    for split in SPLITS:
        annotations = splits_dir / split / "annotations.json"
        image_dir = splits_dir / split / "images"
        if not annotations.is_file():
            missing.append(str(annotations))
        if not image_dir.is_dir():
            missing.append(str(image_dir))
            counts[split] = 0
        else:
            counts[split] = len(
                [
                    path
                    for path in image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                ]
            )

    if missing:
        return {
            "status": "pending",
            "message": f"CP1 COCO splits are missing {len(missing)} path(s)",
            "missing": missing,
            "counts": counts,
        }
    return {
        "status": "ready",
        "message": "Track A COCO splits are present",
        "counts": counts,
    }


def _yolo_dataset_status(dataset_yaml: Path) -> dict[str, Any]:
    try:
        summary = validate_yolo_dataset(dataset_yaml)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "status": "pending",
            "message": str(exc),
        }
    return {
        "status": "ready",
        "message": "YOLO labels and dataset.yaml are ready",
        "summary": summary,
    }


def _training_run_status(run_dir: Path, expected_epochs: int) -> dict[str, Any]:
    try:
        summary = validate_yolov11_run(run_dir)
    except FileNotFoundError as exc:
        return {
            "status": "pending",
            "message": str(exc),
        }
    except ValueError as exc:
        return {
            "status": "invalid",
            "message": str(exc),
        }

    epoch = int(summary["epoch"])
    configured_epochs = int(summary["configured_epochs"])
    if configured_epochs < expected_epochs:
        status = "stub_or_incomplete"
        message = (
            f"YOLO run was configured for {configured_epochs} epochs, "
            f"below the expected real run of {expected_epochs}"
        )
    elif epoch < configured_epochs:
        status = "review_early_stop"
        message = (
            f"YOLO real run was configured for {configured_epochs} epochs but "
            f"ended at epoch {epoch}; verify early stopping in the training log"
        )
    else:
        status = "ready"
        message = (
            f"YOLO training artifacts are present for all {configured_epochs} epochs"
        )
    return {
        "status": status,
        "message": message,
        "summary": summary,
    }


def _spot_check_status(spot_check_dir: Path) -> dict[str, Any]:
    summary_path = spot_check_dir / "summary.json"
    if not summary_path.is_file():
        return {
            "status": "pending",
            "message": f"Missing spot-check summary: {summary_path}",
        }

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    preview_count = len(list(spot_check_dir.glob("*_spot_check.jpg")))
    if not summary or preview_count == 0:
        return {
            "status": "pending",
            "message": (
                f"Spot-check output is incomplete: {len(summary)} summary row(s), "
                f"{preview_count} preview image(s)"
            ),
            "summary_count": len(summary),
            "preview_count": preview_count,
        }
    return {
        "status": "ready",
        "message": f"Spot-check summary exists with {preview_count} preview image(s)",
        "summary_count": len(summary),
        "preview_count": preview_count,
    }


def _print_status(status: dict[str, Any]) -> None:
    labels = {
        "cp1_coco_splits": "CP1 COCO splits",
        "b1_yolo_dataset": "B1 YOLO dataset",
        "b4_training_run": "B4 training run",
        "b5_spot_check": "B5 spot check",
    }
    for key, label in labels.items():
        item = status[key]
        print(f"[{item['status']}] {label}: {item['message']}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--dataset-yaml", default=DEFAULT_DATASET_YAML)
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--spot-check-dir", default=DEFAULT_SPOT_CHECK_DIR)
    parser.add_argument("--expected-epochs", type=int, default=EXPECTED_REAL_EPOCHS)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
