"""Tests for Track A multi-source merging (Kaggle + RDD Dataset 11)."""

from __future__ import annotations

import json
from pathlib import Path

import imagehash
import numpy as np
import pytest
from PIL import Image

from src.data.merge_sources import (
    CANONICAL_NAME_TO_ID,
    discover_roboflow_annotation_files,
    merge_datasets,
    normalise_category_name,
)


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


def _write_source(
    ds_dir: Path,
    images: list[tuple[str, np.ndarray]],
    categories: list[dict],
    annotations: list[dict],
    coco_filename: str = "annotations_coco.json",
) -> Path:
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
    coco_path = ds_dir / coco_filename
    with coco_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f)
    return coco_path


@pytest.mark.parametrize(
    "raw_name,expected",
    [
        ("pothole", "Pothole"),
        ("Pothole", "Pothole"),
        ("MANHOLE", "Manhole"),
        ("alligator-crack", "Alligator Crack"),
        ("Alligator_Crack", "Alligator Crack"),
        ("  patch  ", "Patch"),
        ("crack", None),
        ("unknown-thing", None),
    ],
)
def test_normalise_category_name(raw_name: str, expected: str | None) -> None:
    assert normalise_category_name(raw_name) == expected


def test_merge_datasets_unifies_pothole_and_keeps_source_specific_classes(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "merged"

    kaggle_path = _write_source(
        raw_dir / "kaggle_prepared",
        images=[("k_pothole.jpg", _distinct_image(1)), ("k_manhole.jpg", _distinct_image(2))],
        categories=[
            {"id": 0, "name": "pothole", "supercategory": "damage"},
            {"id": 1, "name": "manhole", "supercategory": "damage"},
        ],
        annotations=[_annotation(0, 0, 0), _annotation(1, 1, 1)],
        coco_filename="instances.json",
    )

    rdd_path = _write_source(
        raw_dir / "rdd" / "train",
        images=[
            ("r_pothole.jpg", _distinct_image(3)),
            ("r_alligator.jpg", _distinct_image(4)),
            ("r_patch.jpg", _distinct_image(5)),
        ],
        categories=[
            {"id": 0, "name": "pothole", "supercategory": "damage"},
            {"id": 1, "name": "alligator-crack", "supercategory": "damage"},
            {"id": 2, "name": "patch", "supercategory": "damage"},
        ],
        annotations=[_annotation(0, 0, 0), _annotation(1, 1, 1), _annotation(2, 2, 2)],
        coco_filename="_annotations.coco.json",
    )

    sources = [
        {"coco_path": kaggle_path, "images_dir": kaggle_path.parent, "source_name": "kaggle"},
        {"coco_path": rdd_path, "images_dir": rdd_path.parent, "source_name": "rdd"},
    ]
    merged = merge_datasets(sources, out_dir, hamming_threshold=5)

    # Fixed 6-class taxonomy always present, in canonical order, even
    # though this test's two sources only ever populate 4 of them.
    assert {c["id"]: c["name"] for c in merged["categories"]} == {
        0: "Pothole", 1: "Manhole", 2: "Alligator Crack", 3: "Patch",
        4: "Longitudinal Crack", 5: "Transverse Crack",
    }

    # 5 unique images total (no duplicates among these distinct ones).
    assert len(merged["images"]) == 5
    assert len(merged["annotations"]) == 5

    # Pothole annotations from BOTH sources collapsed onto the same id.
    pothole_id = CANONICAL_NAME_TO_ID["Pothole"]
    pothole_anns = [a for a in merged["annotations"] if a["category_id"] == pothole_id]
    assert len(pothole_anns) == 2  # one from kaggle, one from rdd

    used_ids = {a["category_id"] for a in merged["annotations"]}
    assert used_ids == {0, 1, 2, 3}  # Pothole, Manhole, Alligator Crack, Patch


def test_merge_datasets_deduplicates_across_sources(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "merged"

    shared_pixels = _distinct_image(seed=42)

    kaggle_path = _write_source(
        raw_dir / "kaggle_prepared",
        images=[("shared.jpg", shared_pixels)],
        categories=[{"id": 0, "name": "pothole", "supercategory": "damage"}],
        annotations=[_annotation(0, 0, 0)],
        coco_filename="instances.json",
    )
    rdd_path = _write_source(
        raw_dir / "rdd" / "train",
        images=[("shared_dup.jpg", shared_pixels)],  # exact pixel duplicate
        categories=[{"id": 0, "name": "pothole", "supercategory": "damage"}],
        annotations=[_annotation(0, 0, 0)],
        coco_filename="_annotations.coco.json",
    )

    sources = [
        {"coco_path": kaggle_path, "images_dir": kaggle_path.parent, "source_name": "kaggle"},
        {"coco_path": rdd_path, "images_dir": rdd_path.parent, "source_name": "rdd"},
    ]
    merged = merge_datasets(sources, out_dir, hamming_threshold=5)

    # The cross-source duplicate was dropped: 2 source images -> 1 unique.
    assert len(merged["images"]) == 1
    assert len(merged["annotations"]) == 1

    dedup_log = out_dir / "dedup_log.csv"
    assert dedup_log.exists()
    rows = dedup_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2  # header + 1 dropped row


def test_discover_roboflow_annotation_files(tmp_path: Path) -> None:
    root = tmp_path / "rdd_road_damage"
    (root / "train").mkdir(parents=True)
    (root / "valid").mkdir(parents=True)
    (root / "train" / "_annotations.coco.json").write_text("{}", encoding="utf-8")
    (root / "valid" / "_annotations.coco.json").write_text("{}", encoding="utf-8")

    found = discover_roboflow_annotation_files(root)

    assert len(found) == 2
    assert all(p.name == "_annotations.coco.json" for p in found)


def test_merge_datasets_skips_unmapped_categories(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "merged"

    coco_path = _write_source(
        raw_dir / "src1",
        images=[("a.jpg", _distinct_image(7)), ("b.jpg", _distinct_image(8))],
        categories=[
            {"id": 0, "name": "pothole", "supercategory": "damage"},
            {"id": 1, "name": "some-other-junk-class", "supercategory": "other"},
        ],
        annotations=[_annotation(0, 0, 0), _annotation(1, 1, 1)],
        coco_filename="instances.json",
    )

    merged = merge_datasets(
        [{"coco_path": coco_path, "images_dir": coco_path.parent, "source_name": "src1"}],
        out_dir,
    )

    # Only the pothole annotation survives; the junk-class one is skipped.
    assert len(merged["annotations"]) == 1
    assert merged["annotations"][0]["category_id"] == CANONICAL_NAME_TO_ID["Pothole"]
