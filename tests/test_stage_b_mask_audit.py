"""Tests for the read-only Stage-B split mask audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2  # type: ignore[reportMissingImports]
import numpy as np
import pytest  # type: ignore[reportMissingImports]

from scripts.audit_stage_b_masks import main
from src.data.stage_b_mask_audit import (
    GalleryCandidate,
    audit_stage_b_splits,
    generate_stage_b_mask_audit,
)
from src.data.stage_b_mask_artifacts import _select_candidates


def test_track_a_requirements_include_geometry_runtime() -> None:
    requirements = Path("requirements-track-a.txt").read_text(encoding="utf-8")

    assert "shapely>=2.0" in requirements


def test_audit_reports_geometry_density_and_provenance(tmp_path: Path) -> None:
    splits_dir = _write_stage_b_fixture(tmp_path / "splits")

    report = audit_stage_b_splits(
        splits_dir,
        query_capacity=1,
        near_rectangle_coverage=0.9,
        low_coverage_threshold=0.25,
    )

    assert report["schema_version"] == "1.0"
    assert report["algorithm"] == {
        "exact_rectangle_tolerance": 1e-06,
        "low_coverage_threshold": 0.25,
        "near_rectangle_coverage": 0.9,
        "near_rectangle_max_vertices": 6,
        "query_capacity": 1,
        "rle_geometry_decoded": False,
    }
    assert [entry["split"] for entry in report["inputs"]] == [
        "train",
        "val",
        "test",
    ]
    assert [entry["path"] for entry in report["inputs"]] == [
        "train/annotations.json",
        "val/annotations.json",
        "test/annotations.json",
    ]
    assert report["totals"]["images"] == 6
    assert report["totals"]["annotations"] == 6
    assert report["totals"]["zero_instance_images"] == 1
    assert report["totals"]["polygon_annotations"] == 5
    assert report["totals"]["rle_annotations"] == 1
    assert report["totals"]["four_vertex_annotations"] == 3
    assert report["totals"]["exact_bbox_rectangles"] == 1
    assert report["totals"]["near_bbox_rectangles"] == 1
    assert report["totals"]["multipart_annotations"] == 1
    assert report["totals"]["invalid_polygon_annotations"] == 1
    assert report["totals"]["low_coverage_annotations"] == 2

    train = next(item for item in report["splits"] if item["split"] == "train")
    assert train["images"] == 4
    assert train["annotations"] == 4
    assert train["zero_instance_images"] == 1
    assert train["instances_per_image"] == {
        "p50": 1,
        "p90": 2,
        "p95": 2,
        "p99": 2,
        "max": 2,
    }
    assert train["images_over_query_capacity"] == [
        {
            "image_id": 3,
            "file_name": "irregular.jpg",
            "instances": 2,
        }
    ]
    assert report["suspicious_images"] == [
        {
            "split": "train",
            "image_id": 3,
            "file_name": "irregular.jpg",
            "instances": 2,
            "codes": ["over_query_capacity"],
        },
        {
            "split": "train",
            "image_id": 4,
            "file_name": "empty.jpg",
            "instances": 0,
            "codes": ["zero_instance_image"],
        },
    ]

    classes = {item["category_name"]: item for item in report["classes"]}
    assert classes["Pothole"]["annotations"] == 1
    assert classes["Pothole"]["exact_bbox_rectangles"] == 1
    assert classes["Patch"]["annotations"] == 5
    assert classes["Patch"]["near_bbox_rectangles"] == 1
    assert classes["Patch"]["multipart_annotations"] == 1
    assert classes["Patch"]["rle_annotations"] == 1
    assert classes["Patch"]["canonical_vertex_histogram"]["4"] == 2

    codes = {
        (entry["annotation_id"], code)
        for entry in report["suspicious_annotations"]
        for code in entry["codes"]
    }
    assert (1, "exact_bbox_rectangle") in codes
    assert (2, "near_bbox_rectangle") in codes
    assert (3, "low_bbox_coverage") in codes
    assert (5, "self_intersecting_polygon") in codes
    assert (6, "rle_segmentation") in codes

    assert report["provenance"] == {
        "annotation_records_with_provenance": 1,
        "annotations_missing_provenance": 5,
        "image_records_with_provenance": 1,
        "images_missing_provenance": 5,
        "recognized_keys": ["dataset_source", "source", "source_name"],
    }


def test_generate_audit_is_deterministic_and_read_only(tmp_path: Path) -> None:
    splits_dir = _write_stage_b_fixture(tmp_path / "splits")
    before = _tree_hashes(splits_dir)

    first = generate_stage_b_mask_audit(
        splits_dir,
        tmp_path / "audit_a",
        samples_per_class=3,
        query_capacity=1,
        seed=42,
    )
    second = generate_stage_b_mask_audit(
        splits_dir,
        tmp_path / "audit_b",
        samples_per_class=3,
        query_capacity=1,
        seed=42,
    )

    assert _tree_hashes(splits_dir) == before
    assert first["report"] == second["report"]
    assert first["manifest"] == second["manifest"]
    assert (tmp_path / "audit_a" / "audit_report.json").read_bytes() == (
        tmp_path / "audit_b" / "audit_report.json"
    ).read_bytes()
    assert (tmp_path / "audit_a" / "summary.md").read_bytes() == (
        tmp_path / "audit_b" / "summary.md"
    ).read_bytes()

    manifest = first["manifest"]
    assert manifest["summary"]["classes"] == 2
    assert manifest["summary"]["previews"] == 4
    assert manifest["summary"]["unavailable"] == 0
    assert manifest["selection"]["strategy"] == (
        "balanced-diagnostics-with-unflagged-reservation"
    )
    assert manifest["selection"]["max_unflagged_reservation_per_class"] == 4
    assert {sample["category_name"] for sample in manifest["samples"]} == {
        "Pothole",
        "Patch",
    }
    assert all(
        not Path(sample["preview"]).is_absolute() for sample in manifest["samples"]
    )
    assert all(sample["preview"].endswith(".png") for sample in manifest["samples"])
    for sample in manifest["samples"]:
        preview = tmp_path / "audit_a" / sample["preview"]
        assert preview.is_file()
        assert (
            hashlib.sha256(preview.read_bytes()).hexdigest() == sample["preview_sha256"]
        )

    summary = (tmp_path / "audit_a" / "summary.md").read_text(encoding="utf-8")
    assert "# Stage-B Instance-Mask Audit" in summary
    assert "No annotation was accepted, rejected, rewritten, or deleted." in summary
    assert "| Pothole | 1 | 1 | 0 |" in summary
    assert "| Patch | 5 | 0 | 1 |" in summary
    assert "[preview]" in summary


def test_gallery_reserves_unflagged_candidates_and_balances_diagnostics() -> None:
    report = {
        "classes": [
            {
                "category_id": 0,
                "category_name": "Pothole",
            }
        ]
    }
    candidates = [
        *[
            _gallery_candidate(
                annotation_id,
                codes=("exact_bbox_rectangle", "four_vertex_polygon"),
            )
            for annotation_id in range(1, 9)
        ],
        *[
            _gallery_candidate(
                annotation_id,
                codes=("near_bbox_rectangle", "four_vertex_polygon"),
            )
            for annotation_id in range(9, 13)
        ],
        _gallery_candidate(13, codes=("self_intersecting_polygon",)),
        _gallery_candidate(14, codes=("low_bbox_coverage",)),
        _gallery_candidate(15, instances_in_image=131),
        _gallery_candidate(16, split="train"),
        _gallery_candidate(17, split="val"),
        _gallery_candidate(18, split="test"),
        _gallery_candidate(19, split="train"),
        _gallery_candidate(20, split="val"),
    ]

    selected, unavailable = _select_candidates(
        report,
        list(reversed(candidates)),
        samples_per_class=16,
        seed=42,
    )

    assert unavailable == []
    assert len(selected) == 16
    assert len({candidate.annotation_id for candidate, _ in selected}) == 16
    sample_kinds = [sample_kind for _, sample_kind in selected]
    assert sample_kinds.count("unflagged_non_rectangular") == 4
    assert {
        candidate.split
        for candidate, sample_kind in selected
        if sample_kind == "unflagged_non_rectangular"
    } == {"train", "val", "test"}
    assert {
        "exact_bbox_rectangle",
        "near_bbox_rectangle",
        "invalid_geometry",
        "low_bbox_coverage",
        "high_instance_image",
    }.issubset(sample_kinds)

    repeated, repeated_unavailable = _select_candidates(
        report,
        candidates,
        samples_per_class=16,
        seed=42,
    )
    assert repeated_unavailable == []
    assert [
        (candidate.annotation_id, sample_kind) for candidate, sample_kind in selected
    ] == [(candidate.annotation_id, sample_kind) for candidate, sample_kind in repeated]


def test_cli_publishes_expected_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    splits_dir = _write_stage_b_fixture(tmp_path / "splits")
    output_dir = tmp_path / "audit"

    exit_code = main(
        [
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(output_dir),
            "--samples-per-class",
            "2",
            "--query-capacity",
            "1",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "audit_report.json").is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "summary.md").is_file()
    captured = capsys.readouterr()
    assert "[OK] Stage-B read-only mask audit completed" in captured.out
    assert "exact rectangles: 1" in captured.out
    assert "near rectangles: 1" in captured.out


def test_cli_rejects_output_inside_dataset_without_mutation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    splits_dir = _write_stage_b_fixture(tmp_path / "splits")
    before = _tree_hashes(splits_dir)
    output_dir = splits_dir / "audit-output"

    exit_code = main(
        [
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 1
    assert _tree_hashes(splits_dir) == before
    assert not output_dir.exists()
    assert "must not be inside the dataset" in capsys.readouterr().err


def test_missing_split_fails_without_partial_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    splits_dir = _write_stage_b_fixture(tmp_path / "splits")
    (splits_dir / "test" / "annotations.json").unlink()
    output_dir = tmp_path / "audit"

    exit_code = main(
        [
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 1
    assert not output_dir.exists()
    assert "Missing test annotation file" in capsys.readouterr().err


def _write_stage_b_fixture(root: Path) -> Path:
    categories = [
        {"id": 0, "name": "Pothole", "supercategory": "damage"},
        {"id": 1, "name": "Patch", "supercategory": "damage"},
    ]
    split_payloads = {
        "train": {
            "images": [
                _image(1, "exact.jpg", source_name="kaggle"),
                _image(2, "near.jpg"),
                _image(3, "irregular.jpg"),
                _image(4, "empty.jpg"),
            ],
            "annotations": [
                _annotation(
                    1,
                    1,
                    0,
                    [2, 2, 10, 10],
                    [[2, 2, 12, 2, 12, 12, 2, 12]],
                    source_name="kaggle",
                ),
                _annotation(
                    2,
                    2,
                    1,
                    [2, 2, 10, 10],
                    [[2, 2, 12, 2, 11.5, 12, 2, 12]],
                ),
                _annotation(
                    3,
                    3,
                    1,
                    [0, 0, 10, 10],
                    [[0, 0, 8, 0, 0, 4]],
                ),
                _annotation(
                    4,
                    3,
                    1,
                    [1, 1, 12, 12],
                    [
                        [1, 1, 4, 1, 2, 4],
                        [10, 10, 13, 10, 11, 13],
                    ],
                ),
            ],
        },
        "val": {
            "images": [_image(10, "invalid.jpg")],
            "annotations": [
                _annotation(
                    5,
                    10,
                    1,
                    [1, 1, 10, 10],
                    [[1, 1, 11, 1, 3, 11, 9, 11, 1, 1]],
                )
            ],
        },
        "test": {
            "images": [_image(20, "rle.jpg")],
            "annotations": [
                {
                    "id": 6,
                    "image_id": 20,
                    "category_id": 1,
                    "bbox": [1, 1, 10, 10],
                    "area": 20,
                    "segmentation": {"counts": "fake", "size": [20, 20]},
                    "iscrowd": 1,
                }
            ],
        },
    }

    for split, payload in split_payloads.items():
        split_dir = root / split
        images_dir = split_dir / "images"
        images_dir.mkdir(parents=True)
        coco = {
            "images": payload["images"],
            "annotations": payload["annotations"],
            "categories": categories,
        }
        (split_dir / "annotations.json").write_text(
            json.dumps(coco),
            encoding="utf-8",
        )
        for image in payload["images"]:
            pixels = np.full(
                (image["height"], image["width"], 3),
                90 + int(image["id"]),
                dtype=np.uint8,
            )
            assert cv2.imwrite(str(images_dir / image["file_name"]), pixels)
    return root


def _image(
    image_id: int,
    file_name: str,
    *,
    source_name: str | None = None,
) -> dict:
    image = {
        "id": image_id,
        "file_name": file_name,
        "width": 20,
        "height": 20,
    }
    if source_name is not None:
        image["source_name"] = source_name
    return image


def _annotation(
    annotation_id: int,
    image_id: int,
    category_id: int,
    bbox: list[float],
    segmentation: list[list[float]],
    *,
    source_name: str | None = None,
) -> dict:
    annotation = {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "area": 1,
        "segmentation": segmentation,
        "iscrowd": 0,
    }
    if source_name is not None:
        annotation["source_name"] = source_name
    return annotation


def _gallery_candidate(
    annotation_id: int,
    *,
    codes: tuple[str, ...] = (),
    split: str = "train",
    instances_in_image: int = 1,
) -> GalleryCandidate:
    return GalleryCandidate(
        split=split,
        category_id=0,
        category_name="Pothole",
        annotation_id=annotation_id,
        image_id=annotation_id,
        file_name=f"{annotation_id}.jpg",
        image_width=20,
        image_height=20,
        annotation={
            "id": annotation_id,
            "image_id": annotation_id,
            "category_id": 0,
            "bbox": [1, 1, 10, 10],
            "segmentation": [[1, 1, 11, 1, 8, 6, 11, 11, 1, 11]],
            "area": 75,
            "iscrowd": 0,
        },
        codes=codes,
        coverage_ratio=0.75,
        canonical_vertex_count=5,
        instances_in_image=instances_in_image,
    )


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
