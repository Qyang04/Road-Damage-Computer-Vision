"""Tests for Track A stratified train/val/test splitting."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.splitter import get_dominant_class, split_dataset


def _build_merged_dataset(tmp_path: Path, n_images: int = 200) -> tuple[Path, Path]:
    """Fabricate a merged COCO dataset with a controlled class distribution."""
    images_dir = tmp_path / "merged" / "images"
    images_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)

    images, annotations = [], []
    ann_id = 0
    for img_id in range(n_images):
        filename = f"img_{img_id:06d}.jpg"
        Image.fromarray(
            rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        ).save(images_dir / filename)
        images.append({"id": img_id, "file_name": filename, "width": 32, "height": 32})

        # Dominant class cycles over 5 classes -> 40 images per stratum.
        dominant = img_id % 5
        for _ in range(2):
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": dominant,
                "segmentation": [[1.0, 1.0, 10.0, 1.0, 10.0, 10.0]],
                "bbox": [1.0, 1.0, 9.0, 9.0],
                "area": 81.0,
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "info": {},
        "categories": [
            {"id": i, "name": f"D{i}", "supercategory": "damage"} for i in range(5)
        ],
        "images": images,
        "annotations": annotations,
    }
    coco_path = tmp_path / "merged" / "instances.json"
    with coco_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f)
    return coco_path, images_dir


def test_get_dominant_class() -> None:
    anns = [{"category_id": 3}, {"category_id": 3}, {"category_id": 6}]
    assert get_dominant_class(anns) == 3
    assert get_dominant_class([]) == -1


def test_split_has_no_leakage_and_correct_ratios(tmp_path: Path) -> None:
    coco_path, images_dir = _build_merged_dataset(tmp_path)
    out_dir = tmp_path / "splits"

    splits = split_dataset(coco_path, images_dir, out_dir, seed=42)

    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert len(all_ids) == len(set(all_ids)), "image_id leaked across splits"
    assert len(all_ids) == 200

    assert len(splits["train"]) == 140  # 70%
    assert len(splits["val"]) == 30    # 15%
    assert len(splits["test"]) == 30   # 15%


def test_split_class_balance_within_tolerance(tmp_path: Path) -> None:
    coco_path, images_dir = _build_merged_dataset(tmp_path)
    out_dir = tmp_path / "splits"

    split_dataset(coco_path, images_dir, out_dir, seed=42)

    # Class proportions in each split stay within +-5% of each other
    # (report Table XII tolerance).
    proportions: dict[str, dict[int, float]] = {}
    for split_name in ("train", "val", "test"):
        with (out_dir / split_name / "annotations.json").open(encoding="utf-8") as f:
            split_coco = json.load(f)
        counts = Counter(a["category_id"] for a in split_coco["annotations"])
        total = sum(counts.values())
        proportions[split_name] = {c: n / total for c, n in counts.items()}

    for cls in range(5):
        values = [proportions[s].get(cls, 0.0) for s in ("train", "val", "test")]
        assert max(values) - min(values) <= 0.05


def test_split_survives_singleton_dominant_class(tmp_path: Path) -> None:
    # Regression: one image whose dominant class appears nowhere else (the
    # real dataset's lone D0w0 image) must not crash StratifiedShuffleSplit.
    coco_path, images_dir = _build_merged_dataset(tmp_path, n_images=100)
    with coco_path.open(encoding="utf-8") as f:
        coco = json.load(f)
    singleton_id = 0  # rewrite image 0's annotations to a unique class
    for ann in coco["annotations"]:
        if ann["image_id"] == singleton_id:
            ann["category_id"] = 9
    coco["categories"].append({"id": 9, "name": "D9", "supercategory": "damage"})
    with coco_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f)

    splits = split_dataset(coco_path, images_dir, tmp_path / "splits", seed=42)

    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert len(all_ids) == len(set(all_ids)) == 100


def test_split_writes_images_and_valid_annotations(tmp_path: Path) -> None:
    coco_path, images_dir = _build_merged_dataset(tmp_path, n_images=50)
    out_dir = tmp_path / "splits"

    splits = split_dataset(coco_path, images_dir, out_dir, seed=42)

    for split_name, ids in splits.items():
        split_dir = out_dir / split_name
        assert len(list((split_dir / "images").glob("*.jpg"))) == len(ids)
        with (split_dir / "annotations.json").open(encoding="utf-8") as f:
            split_coco = json.load(f)
        image_ids_in_json = {img["id"] for img in split_coco["images"]}
        assert image_ids_in_json == set(ids)
        for ann in split_coco["annotations"]:
            assert ann["image_id"] in image_ids_in_json
