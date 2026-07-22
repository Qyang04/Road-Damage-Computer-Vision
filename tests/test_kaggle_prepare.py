"""Tests for Track A Kaggle dataset preparation (Crack class removal)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.kaggle_prepare import remove_crack_class


def _write_fake_kaggle_dataset(raw_dir: Path) -> None:
    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    filenames = ["a.jpg", "b.jpg", "c.jpg"]
    for name in filenames:
        pixels = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(images_dir / name)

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
            {"id": 0, "image_id": 0, "category_id": 0, "bbox": [1, 1, 5, 5],
             "segmentation": [[1, 1, 6, 1, 6, 6, 1, 6]], "area": 25, "iscrowd": 0},
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5],
             "segmentation": [[1, 1, 6, 1, 6, 6, 1, 6]], "area": 25, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [1, 1, 5, 5],
             "segmentation": [[1, 1, 6, 1, 6, 6, 1, 6]], "area": 25, "iscrowd": 0},
        ],
    }
    with (raw_dir / "annotations_coco.json").open("w", encoding="utf-8") as f:
        json.dump(coco, f)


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
            {"id": 0, "image_id": 0, "category_id": 0, "bbox": [1, 1, 2, 2],
             "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]], "area": 4, "iscrowd": 0},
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
