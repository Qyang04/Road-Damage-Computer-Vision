"""Tests for Track A Kaggle dataset preparation (Crack removal + segmentation).

The real annotations_coco.json ships bbox-only (no "segmentation" key) —
confirmed by inspecting a live annotation. Instance-segmentation masks
have to be pulled from labels/*.txt (4-point quadrilaterals) instead, so
these fixtures deliberately omit "segmentation" from the fabricated COCO
JSON, matching the real dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.kaggle_prepare import (
    _attach_segmentation_polygons,
    _load_polygon_labels,
    remove_crack_class,
)


def _write_fake_kaggle_dataset(raw_dir: Path, with_labels: bool = False) -> None:
    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    filenames = ["a.jpg", "b.jpg", "c.jpg"]
    for name in filenames:
        pixels = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(images_dir / name)

    # No "segmentation" key — matches the real annotations_coco.json.
    coco = {
        "info": {},
        "categories": [
            {"id": 0, "name": "Pothole", "supercategory": "damage"},
            {"id": 1, "name": "Crack", "supercategory": "damage"},
            {"id": 2, "name": "Manhole", "supercategory": "damage"},
        ],
        "images": [
            {"id": 0, "file_name": "a.jpg", "width": 32, "height": 32},
            {"id": 1, "file_name": "b.jpg", "width": 32, "height": 32},
            {"id": 2, "file_name": "c.jpg", "width": 32, "height": 32},
        ],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0},
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0},
        ],
    }
    with (raw_dir / "annotations_coco.json").open("w", encoding="utf-8") as f:
        json.dump(coco, f)

    if with_labels:
        labels_dir = raw_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        # Quad matching each bbox above ([1,1,5,5] -> corners (1,1)-(6,1)-(6,6)-(1,6)),
        # normalized to the 32x32 image size.
        quad_norm = "0.03125 0.03125 0.1875 0.03125 0.1875 0.1875 0.03125 0.1875"
        (labels_dir / "a.txt").write_text(f"0 {quad_norm}\n", encoding="utf-8")
        (labels_dir / "b.txt").write_text(f"1 {quad_norm}\n", encoding="utf-8")
        (labels_dir / "c.txt").write_text(f"2 {quad_norm}\n", encoding="utf-8")


def test_remove_crack_class_drops_annotations_and_remaps_ids(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "filtered"
    _write_fake_kaggle_dataset(raw_dir)

    filtered = remove_crack_class(
        raw_coco_path=raw_dir / "annotations_coco.json",
        raw_images_dir=raw_dir / "images",
        output_dir=out_dir,
    )

    # Crack is gone; Pothole and Manhole remain, remapped to 0 and 1.
    names = {c["name"] for c in filtered["categories"]}
    assert names == {"Pothole", "Manhole"}
    ids = {c["id"] for c in filtered["categories"]}
    assert ids == {0, 1}

    # Only 2 of the 3 original annotations survive (the Crack one is dropped).
    assert len(filtered["annotations"]) == 2
    surviving_cat_ids = {a["category_id"] for a in filtered["annotations"]}
    assert surviving_cat_ids == {0, 1}

    # All 3 images are still copied across, including b.jpg (was Crack-only,
    # now has zero annotations, but is kept as a valid background image).
    assert len(filtered["images"]) == 3
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        assert (out_dir / "images" / name).exists()

    # Written to disk correctly.
    with (out_dir / "annotations" / "instances.json").open(encoding="utf-8") as f:
        on_disk = json.load(f)
    assert len(on_disk["annotations"]) == 2


def test_remove_crack_class_handles_missing_crack_category(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "filtered"
    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True)
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(images_dir / "x.jpg")

    coco = {
        "info": {},
        "categories": [{"id": 0, "name": "Pothole", "supercategory": "damage"}],
        "images": [{"id": 0, "file_name": "x.jpg", "width": 16, "height": 16}],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0, "bbox": [1, 1, 2, 2], "area": 4, "iscrowd": 0},
        ],
    }
    with (raw_dir / "annotations_coco.json").open("w", encoding="utf-8") as f:
        json.dump(coco, f)

    filtered = remove_crack_class(
        raw_coco_path=raw_dir / "annotations_coco.json",
        raw_images_dir=raw_dir / "images",
        output_dir=out_dir,
    )
    assert len(filtered["annotations"]) == 1
    assert filtered["categories"][0]["name"] == "Pothole"


def test_load_polygon_labels_parses_and_denormalises(tmp_path: Path) -> None:
    labels_path = tmp_path / "a.txt"
    labels_path.write_text("0 0.0 0.0 0.5 0.0 0.5 0.5 0.0 0.5\n", encoding="utf-8")

    by_class = _load_polygon_labels(labels_path, width=100.0, height=200.0)

    assert set(by_class) == {0}
    assert by_class[0] == [[0.0, 0.0, 50.0, 0.0, 50.0, 100.0, 0.0, 100.0]]


def test_load_polygon_labels_missing_file_returns_empty(tmp_path: Path) -> None:
    assert _load_polygon_labels(tmp_path / "missing.txt", 100.0, 100.0) == {}


def test_remove_crack_class_attaches_segmentation_from_labels(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "filtered"
    _write_fake_kaggle_dataset(raw_dir, with_labels=True)

    filtered = remove_crack_class(
        raw_coco_path=raw_dir / "annotations_coco.json",
        raw_images_dir=raw_dir / "images",
        output_dir=out_dir,
        raw_labels_dir=raw_dir / "labels",
    )

    # Both surviving annotations (Pothole, Manhole) got a real polygon —
    # not just an empty/missing segmentation field.
    assert len(filtered["annotations"]) == 2
    for ann in filtered["annotations"]:
        assert ann["segmentation"] == [[1.0, 1.0, 6.0, 1.0, 6.0, 6.0, 1.0, 6.0]]


def test_attach_segmentation_polygons_counts_unmatched(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 0, "file_name": "a.jpg", "width": 32, "height": 32}],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0},
        ],
    }
    # No labels/ directory at all -> nothing to attach.
    n_missing = _attach_segmentation_polygons(coco, tmp_path / "no_such_labels_dir")

    assert n_missing == 1
    assert "segmentation" not in coco["annotations"][0]
