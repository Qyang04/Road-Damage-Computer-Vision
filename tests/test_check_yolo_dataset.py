"""Tests for the YOLO dataset readiness checker."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from scripts.check_yolo_dataset import validate_yolo_dataset


def test_validate_yolo_dataset_accepts_valid_segmentation_dataset(
    tmp_path: Path,
) -> None:
    dataset_yaml = _write_dataset(tmp_path)

    summary = validate_yolo_dataset(dataset_yaml)

    assert summary == {
        "train": {"images": 1, "labels": 1, "instances": 1},
        "val": {"images": 1, "labels": 1, "instances": 1},
        "test": {"images": 1, "labels": 1, "instances": 1},
    }


def test_validate_yolo_dataset_rejects_missing_label_file(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "val" / "labels" / "val_001.txt").unlink()

    with pytest.raises(ValueError, match="val has 1 image"):
        validate_yolo_dataset(dataset_yaml)


def test_validate_yolo_dataset_rejects_bad_normalized_coordinate(
    tmp_path: Path,
) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "test" / "labels" / "test_001.txt").write_text(
        "0 0.0 0.0 1.2 0.0 1.0 1.0",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outside normalized"):
        validate_yolo_dataset(dataset_yaml)


def test_validate_yolo_dataset_rejects_non_finite_coordinate(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "train" / "labels" / "train_001.txt").write_text(
        f"0 0.0 0.0 {math.nan} 0.0 1.0 1.0",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-finite"):
        validate_yolo_dataset(dataset_yaml)


def test_validate_yolo_dataset_rejects_zero_area_polygon(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "train" / "labels" / "train_001.txt").write_text(
        "0 0.0 0.0 0.5 0.5 1.0 1.0",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="zero-area"):
        validate_yolo_dataset(dataset_yaml)


def test_validate_yolo_dataset_accepts_thin_non_zero_polygon(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "train" / "labels" / "train_001.txt").write_text(
        "0 0.0 0.0 1.0 0.0 1.0 0.000001",
        encoding="utf-8",
    )

    summary = validate_yolo_dataset(dataset_yaml)

    assert summary["train"]["instances"] == 1


def _write_dataset(root: Path) -> Path:
    for split in ("train", "val", "test"):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        (image_dir / f"{split}_001.jpg").write_bytes(b"fake image")
        (label_dir / f"{split}_001.txt").write_text(
            "0 0.000000 0.000000 1.000000 0.000000 1.000000 1.000000",
            encoding="utf-8",
        )

    dataset_yaml = root / "dataset.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(root.resolve()),
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "nc": 1,
                "names": ["D00"],
            }
        ),
        encoding="utf-8",
    )
    return dataset_yaml
