"""Tests for Track A dataset merging and deduplication."""

from __future__ import annotations

import json
from pathlib import Path

import imagehash
import numpy as np
import pytest
import yaml
from PIL import Image

from src.data.merger import CLASS_NAME_TO_ID, merge_datasets

ROOT = Path(__file__).resolve().parents[1]


def _write_fake_roboflow_dataset(
    ds_dir: Path,
    images: list[tuple[str, np.ndarray]],
    categories: list[dict],
    annotations: list[dict],
) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    coco_images = []
    for img_id, (filename, pixels) in enumerate(images):
        Image.fromarray(pixels).save(ds_dir / filename)
        coco_images.append({
            "id": img_id,
            "file_name": filename,
            "width": pixels.shape[1],
            "height": pixels.shape[0],
        })
    coco = {
        "info": {},
        "categories": categories,
        "images": coco_images,
        "annotations": annotations,
    }
    with (ds_dir / "_annotations.coco.json").open("w", encoding="utf-8") as f:
        json.dump(coco, f)


def _distinct_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)


def _annotation(ann_id: int, image_id: int, category_id: int) -> dict:
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": [[10.0, 10.0, 30.0, 10.0, 30.0, 30.0, 10.0, 30.0]],
        "bbox": [10.0, 10.0, 20.0, 20.0],
        "area": 400.0,
        "iscrowd": 0,
    }


def test_merge_deduplicates_and_remaps_class_ids(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "merged"

    shared_pixels = _distinct_image(seed=1)

    # Dataset 1: local category id 5 named D40 (must remap to unified id 6).
    _write_fake_roboflow_dataset(
        raw_dir / "ds1_road_damage" / "train",
        images=[("a.jpg", shared_pixels), ("b.jpg", _distinct_image(seed=2))],
        categories=[{"id": 5, "name": "D40", "supercategory": "damage"}],
        annotations=[_annotation(0, 0, 5), _annotation(1, 1, 5)],
    )
    # Dataset 2: exact pixel duplicate of a.jpg plus one unknown category.
    _write_fake_roboflow_dataset(
        raw_dir / "ds2_road_damage" / "train",
        images=[("dup.jpg", shared_pixels), ("c.jpg", _distinct_image(seed=3))],
        categories=[
            {"id": 0, "name": "D00", "supercategory": "damage"},
            {"id": 1, "name": "not-a-damage-class", "supercategory": "other"},
        ],
        annotations=[_annotation(0, 0, 0), _annotation(1, 1, 0), _annotation(2, 1, 1)],
    )

    merged = merge_datasets(raw_dir, out_dir, hamming_threshold=10)

    # The duplicate image was dropped: 4 source images -> 3 unique.
    assert len(merged["images"]) == 3

    # No surviving pair of images is within the Hamming threshold.
    hashes = [
        imagehash.phash(Image.open(out_dir / "images" / img["file_name"]))
        for img in merged["images"]
    ]
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            assert hashes[i] - hashes[j] > 10

    # Class IDs were remapped by name onto the unified taxonomy, and the
    # unknown category was dropped.
    used_ids = {a["category_id"] for a in merged["annotations"]}
    assert used_ids <= set(CLASS_NAME_TO_ID.values())
    assert 6 in used_ids  # D40 remapped from local id 5
    assert 0 in used_ids  # D00

    # Output categories match config.yaml -> classes exactly.
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        config_classes = yaml.safe_load(f)["classes"]
    merged_classes = {c["id"]: c["name"] for c in merged["categories"]}
    assert merged_classes == config_classes

    # Segmentation stays polygonal (not RLE).
    for ann in merged["annotations"]:
        assert isinstance(ann["segmentation"], list)
        assert isinstance(ann["segmentation"][0], list)

    # Written JSON is valid COCO with the required top-level keys.
    with (out_dir / "annotations" / "instances.json").open(encoding="utf-8") as f:
        on_disk = json.load(f)
    assert set(on_disk) >= {"categories", "images", "annotations"}


def test_merge_raises_when_no_datasets_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        merge_datasets(tmp_path / "empty_raw", tmp_path / "merged")
