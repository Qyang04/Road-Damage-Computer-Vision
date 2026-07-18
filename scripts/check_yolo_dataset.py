"""Validate a YOLO segmentation dataset before launching training."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def validate_yolo_dataset(dataset_yaml_path: str | Path) -> dict[str, dict[str, int]]:
    """Validate image/label pairing and YOLO-seg label contents.

    Returns per-split counts when the dataset is valid. Raises ValueError or
    FileNotFoundError with actionable messages when a training-blocking issue
    is found.
    """

    yaml_path = Path(dataset_yaml_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing dataset.yaml: {yaml_path}")

    dataset_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(dataset_cfg["path"])
    names = dataset_cfg["names"]
    nc = int(dataset_cfg["nc"])
    if nc != len(names):
        raise ValueError(f"dataset.yaml nc={nc} but names has {len(names)} entries")

    summary: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        image_dir = root / dataset_cfg[split]
        label_dir = image_dir.parent / "labels"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image directory: {image_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} label directory: {label_dir}")

        image_stems = {
            path.stem
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        }
        label_paths = sorted(path for path in label_dir.glob("*.txt") if path.is_file())
        label_stems = {path.stem for path in label_paths}

        missing_labels = sorted(image_stems - label_stems)
        orphan_labels = sorted(label_stems - image_stems)
        if missing_labels:
            raise ValueError(
                f"{split} has {len(missing_labels)} image(s) without labels; "
                f"first: {missing_labels[0]}"
            )
        if orphan_labels:
            raise ValueError(
                f"{split} has {len(orphan_labels)} label(s) without images; "
                f"first: {orphan_labels[0]}"
            )

        row_count = 0
        for label_path in label_paths:
            row_count += _validate_label_file(label_path, nc)

        summary[split] = {
            "images": len(image_stems),
            "labels": len(label_paths),
            "instances": row_count,
        }

    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = validate_yolo_dataset(args.dataset_yaml)
    for split, counts in summary.items():
        print(
            f"[{split}] {counts['images']} images, "
            f"{counts['labels']} label files, {counts['instances']} instances"
        )
    print("[OK] YOLO dataset is ready for Ultralytics training")
    return 0


def _validate_label_file(label_path: Path, nc: int) -> int:
    row_count = 0
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 7:
            raise ValueError(
                f"{label_path}:{line_number} must contain class_id plus at least 3 points"
            )

        class_id = int(parts[0])
        if not 0 <= class_id < nc:
            raise ValueError(
                f"{label_path}:{line_number} class_id {class_id} outside [0, {nc - 1}]"
            )

        coords = [float(value) for value in parts[1:]]
        if len(coords) % 2 != 0:
            raise ValueError(f"{label_path}:{line_number} has an odd coordinate count")
        if any(not math.isfinite(value) for value in coords):
            raise ValueError(
                f"{label_path}:{line_number} contains a non-finite coordinate"
            )
        if any(value < 0.0 or value > 1.0 for value in coords):
            raise ValueError(
                f"{label_path}:{line_number} has coordinate outside normalized [0, 1]"
            )
        if _polygon_area(coords) <= 0.0:
            raise ValueError(
                f"{label_path}:{line_number} contains a zero-area polygon"
            )
        row_count += 1
    return row_count


def _polygon_area(coords: list[float]) -> float:
    points = list(zip(coords[0::2], coords[1::2]))
    doubled_area = sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )
    return abs(doubled_area) / 2.0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-yaml", default="data/splits/dataset.yaml")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
