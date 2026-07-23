"""Tests for the Pothole-Mix mask-to-COCO-polygon conversion."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.data.pothole_mix_prepare import (
    _extract_polygons_from_mask,
    prepare_pothole_mix_dataset,
)


def _solid_mask(height: int, width: int, blobs: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Build a black mask with white rectangular blobs at the given (x, y, w, h)."""
    mask = np.zeros((height, width, 3), dtype=np.uint8)
    for x, y, w, h in blobs:
        mask[y : y + h, x : x + w] = (255, 255, 255)
    return mask


def test_extract_polygons_finds_one_polygon_per_disconnected_blob() -> None:
    mask = _solid_mask(100, 100, [(5, 5, 20, 20), (60, 60, 20, 20)])

    polygons = _extract_polygons_from_mask(mask, min_area=1.0)

    assert len(polygons) == 2
    for poly in polygons:
        assert poly["area"] > 0
        assert len(poly["segmentation"]) >= 6
        assert len(poly["segmentation"]) % 2 == 0


def test_extract_polygons_merges_specks_only_a_few_pixels_apart() -> None:
    # Simulates one crack rasterised as a sparse row of nearby specks
    # (as opposed to one solid stroke) - closing should bridge these
    # small (<7px) gaps into a single instance rather than many.
    mask = _solid_mask(
        100, 100,
        [(10, 10, 2, 2), (15, 10, 2, 2), (20, 10, 2, 2), (25, 10, 2, 2)],
    )

    polygons = _extract_polygons_from_mask(mask, min_area=1.0)

    assert len(polygons) == 1


def test_extract_polygons_keeps_distant_clusters_separate_despite_closing() -> None:
    # Two genuinely separate cracks, each internally speckled but far
    # apart from each other - closing must not fuse them together.
    cluster_a = [(10, 10, 2, 2), (15, 10, 2, 2), (20, 10, 2, 2)]
    cluster_b = [(70, 70, 2, 2), (75, 70, 2, 2), (80, 70, 2, 2)]
    mask = _solid_mask(100, 100, cluster_a + cluster_b)

    polygons = _extract_polygons_from_mask(mask, min_area=1.0)

    assert len(polygons) == 2


def test_extract_polygons_drops_blobs_below_min_area() -> None:
    mask = _solid_mask(100, 100, [(5, 5, 20, 20), (60, 60, 2, 2)])

    polygons = _extract_polygons_from_mask(mask, min_area=50.0)

    assert len(polygons) == 1


def test_extract_polygons_returns_empty_for_blank_mask() -> None:
    mask = np.zeros((50, 50, 3), dtype=np.uint8)

    polygons = _extract_polygons_from_mask(mask, min_area=1.0)

    assert polygons == []


def _write_image(path: Path, height: int, width: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(path), image)


def _write_mask(path: Path, height: int, width: int, blobs: list[tuple[int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), _solid_mask(height, width, blobs))


def test_prepare_pothole_mix_dataset_converts_matched_pairs(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    class_map = {"Potholes": "Pothole", "Aligator crack": "Alligator Crack"}

    _write_image(source_root / "Potholes" / "Images" / "0001.png", 100, 100)
    _write_mask(source_root / "Potholes" / "Masks" / "0001.png", 100, 100, [(10, 10, 20, 20)])

    _write_image(source_root / "Aligator crack" / "Images" / "0001.png", 100, 100)
    _write_mask(
        source_root / "Aligator crack" / "Masks" / "0001.png", 100, 100, [(30, 30, 15, 15)]
    )

    output_dir = tmp_path / "prepared"
    merged = prepare_pothole_mix_dataset(source_root, output_dir, class_folder_map=class_map)

    assert len(merged["images"]) == 2
    assert len(merged["annotations"]) == 2
    category_names = {c["name"] for c in merged["categories"]}
    assert category_names == {"Pothole", "Alligator Crack"}

    # Filenames are class-prefixed so identical stems across folders don't collide.
    filenames = {img["file_name"] for img in merged["images"]}
    assert any("potholes" in name for name in filenames)
    assert any("aligator_crack" in name for name in filenames)
    for img in merged["images"]:
        assert (output_dir / "images" / img["file_name"]).exists()

    with (output_dir / "annotations" / "instances.json").open(encoding="utf-8") as f:
        on_disk = json.load(f)
    assert on_disk == merged


def test_prepare_pothole_mix_dataset_skips_images_with_no_matching_mask(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    class_map = {"Potholes": "Pothole"}

    _write_image(source_root / "Potholes" / "Images" / "0001.png", 100, 100)
    _write_mask(source_root / "Potholes" / "Masks" / "0001.png", 100, 100, [(10, 10, 20, 20)])
    _write_image(source_root / "Potholes" / "Images" / "0002.png", 100, 100)
    # No mask written for 0002.png.

    output_dir = tmp_path / "prepared"
    merged = prepare_pothole_mix_dataset(source_root, output_dir, class_folder_map=class_map)

    assert len(merged["images"]) == 1
    assert merged["images"][0]["file_name"].endswith("000000.png")


def test_prepare_pothole_mix_dataset_skips_images_with_blank_mask(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    class_map = {"Potholes": "Pothole"}

    _write_image(source_root / "Potholes" / "Images" / "0001.png", 100, 100)
    _write_mask(source_root / "Potholes" / "Masks" / "0001.png", 100, 100, [])

    output_dir = tmp_path / "prepared"
    merged = prepare_pothole_mix_dataset(source_root, output_dir, class_folder_map=class_map)

    assert merged["images"] == []
    assert merged["annotations"] == []


def test_prepare_pothole_mix_dataset_resizes_mismatched_mask_size(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    class_map = {"Potholes": "Pothole"}

    _write_image(source_root / "Potholes" / "Images" / "0001.png", 200, 200)
    # Mask at a different resolution than its image.
    _write_mask(source_root / "Potholes" / "Masks" / "0001.png", 100, 100, [(10, 10, 20, 20)])

    output_dir = tmp_path / "prepared"
    merged = prepare_pothole_mix_dataset(source_root, output_dir, class_folder_map=class_map)

    assert len(merged["images"]) == 1
    assert merged["images"][0]["width"] == 200
    assert merged["images"][0]["height"] == 200
