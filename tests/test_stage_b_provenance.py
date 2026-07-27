"""Tests for read-only Stage-B provenance reconstruction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]

from scripts.reconstruct_stage_b_provenance import main
from src.data.stage_b_provenance import (
    SourceSpec,
    reconstruct_stage_b_provenance,
)


def test_reconstruction_resolves_exact_image_and_annotation_without_mutation(
    tmp_path: Path,
) -> None:
    splits_dir = _write_splits(
        tmp_path / "splits",
        train_images=[
            (100, "img_000100.jpg", b"matched-image"),
            (101, "img_000101.jpg", b"unmatched-image"),
        ],
        train_annotations=[
            _annotation(900, 100, 0, [1, 2, 10, 8]),
            _annotation(901, 101, 0, [2, 3, 6, 5]),
        ],
    )
    source = _write_source(
        tmp_path / "sources" / "rdd",
        source_dataset="rdd_dataset_11_v2",
        source_version="v2",
        image_id=17,
        file_name="original_rdd.jpg",
        image_bytes=b"matched-image",
        annotation=_annotation(44, 17, 0, [1, 2, 10, 8]),
        category_name="pothole",
    )
    before = _tree_hashes(splits_dir)

    report = reconstruct_stage_b_provenance(
        splits_dir,
        tmp_path / "provenance",
        source_specs=[source],
    )

    assert _tree_hashes(splits_dir) == before
    assert report["schema_version"] == "1.0"
    assert report["algorithm"] == {
        "annotation_match_priority": [
            "canonical_class_plus_exact_geometry",
            "canonical_class_plus_bbox",
        ],
        "image_id_ranges_used": False,
        "image_match": "sha256_exact_file_bytes",
        "perceptual_hash_enabled": False,
    }
    assert report["summary"] == {
        "annotations_ambiguous": 0,
        "annotations_resolved": 1,
        "annotations_total": 2,
        "annotations_unresolved": 1,
        "images_ambiguous": 0,
        "images_resolved": 1,
        "images_total": 2,
        "images_unresolved": 1,
        "r2_exit_gate_passed": False,
    }
    assert report["coverage"]["resolved_images_by_source"] == {
        "rdd_dataset_11_v2": 1
    }
    assert report["coverage"]["resolved_annotations_by_source_and_class"] == [
        {
            "annotations": 1,
            "category_name": "Pothole",
            "source_dataset": "rdd_dataset_11_v2",
        }
    ]
    assert report["coverage"]["unresolved_image_reasons"] == {
        "no_exact_source_image_hash_match": 1
    }
    assert report["coverage"]["unresolved_annotation_reasons"] == {
        "source_image_unresolved": 1
    }

    images = {item["image_id"]: item for item in report["images"]}
    assert images[100]["status"] == "resolved"
    assert images[100]["confidence"] == "high"
    assert images[100]["evidence"] == ["sha256_exact_file_bytes"]
    assert images[100]["source"]["dataset"] == "rdd_dataset_11_v2"
    assert images[100]["source"]["version"] == "v2"
    assert images[100]["source"]["original_image_id"] == 17
    assert images[100]["source"]["original_file_name"] == "original_rdd.jpg"
    assert images[101]["status"] == "unresolved"
    assert images[101]["reason"] == "no_exact_source_image_hash_match"

    annotations = {item["annotation_id"]: item for item in report["annotations"]}
    assert annotations[900]["status"] == "resolved"
    assert annotations[900]["evidence"] == [
        "sha256_exact_file_bytes",
        "canonical_class_plus_exact_geometry",
    ]
    assert annotations[900]["source"]["original_annotation_id"] == 44
    assert annotations[901]["status"] == "unresolved"
    assert annotations[901]["reason"] == "source_image_unresolved"

    output_dir = tmp_path / "provenance"
    assert json.loads(
        (output_dir / "provenance_report.json").read_text(encoding="utf-8")
    ) == report
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")
    assert "No dataset file was rewritten, moved, quarantined, or deleted." in summary
    assert "R2 exit gate: **NOT PASSED**" in summary


def test_duplicate_hash_is_resolved_only_when_geometry_identifies_one_source(
    tmp_path: Path,
) -> None:
    splits_dir = _write_splits(
        tmp_path / "splits",
        train_images=[(100, "img_000100.jpg", b"shared-image")],
        train_annotations=[_annotation(900, 100, 0, [10, 10, 12, 12])],
    )
    kaggle = _write_source(
        tmp_path / "sources" / "kaggle",
        source_dataset="kaggle_road_damage_rome_sacrofano",
        source_version="unspecified",
        image_id=1,
        file_name="shared_kaggle.jpg",
        image_bytes=b"shared-image",
        annotation=_annotation(1, 1, 0, [1, 1, 4, 4]),
        category_name="Pothole",
        original_annotation_type="bbox_plus_four_point_quadrilateral",
        geometry_transformed=True,
    )
    rdd = _write_source(
        tmp_path / "sources" / "rdd",
        source_dataset="rdd_dataset_11_v2",
        source_version="v2",
        image_id=2,
        file_name="shared_rdd.jpg",
        image_bytes=b"shared-image",
        annotation=_annotation(2, 2, 7, [10, 10, 12, 12]),
        category_name="pothole",
    )

    report = reconstruct_stage_b_provenance(
        splits_dir,
        tmp_path / "provenance",
        source_specs=[kaggle, rdd],
    )

    assert report["summary"]["images_resolved"] == 1
    assert report["images"][0]["source"]["dataset"] == "rdd_dataset_11_v2"
    assert report["images"][0]["evidence"] == [
        "sha256_exact_file_bytes",
        "annotation_geometry_disambiguation",
    ]
    assert report["annotations"][0]["source"]["original_annotation_id"] == 2


def test_identical_source_evidence_remains_ambiguous(tmp_path: Path) -> None:
    splits_dir = _write_splits(
        tmp_path / "splits",
        train_images=[(100, "img_000100.jpg", b"shared-image")],
        train_annotations=[_annotation(900, 100, 0, [1, 2, 10, 8])],
    )
    sources = [
        _write_source(
            tmp_path / "sources" / name,
            source_dataset=name,
            source_version="v1",
            image_id=index,
            file_name=f"{name}.jpg",
            image_bytes=b"shared-image",
            annotation=_annotation(index, index, 0, [1, 2, 10, 8]),
            category_name="Pothole",
        )
        for index, name in enumerate(("source_a", "source_b"), start=1)
    ]

    report = reconstruct_stage_b_provenance(
        splits_dir,
        tmp_path / "provenance",
        source_specs=sources,
    )

    assert report["summary"]["images_ambiguous"] == 1
    assert report["summary"]["annotations_ambiguous"] == 1
    assert report["images"][0]["status"] == "ambiguous"
    assert report["images"][0]["reason"] == "multiple_equally_supported_sources"
    assert {item["dataset"] for item in report["images"][0]["candidates"]} == {
        "source_a",
        "source_b",
    }
    assert report["annotations"][0]["status"] == "ambiguous"
    assert report["summary"]["r2_exit_gate_passed"] is False


def test_final_category_ids_are_resolved_from_coco_contract_not_fixed_order(
    tmp_path: Path,
) -> None:
    splits_dir = _write_splits(
        tmp_path / "splits",
        train_images=[(100, "img_000100.jpg", b"matched-image")],
        train_annotations=[_annotation(900, 100, 42, [1, 2, 10, 8])],
        categories=[
            {"id": 42, "name": "Pothole", "supercategory": "damage"},
            {"id": 9, "name": "Manhole", "supercategory": "damage"},
        ],
    )
    source = _write_source(
        tmp_path / "sources" / "rdd",
        source_dataset="rdd_dataset_11_v2",
        source_version="v2",
        image_id=17,
        file_name="original_rdd.jpg",
        image_bytes=b"matched-image",
        annotation=_annotation(44, 17, 7, [1, 2, 10, 8]),
        category_name="pothole",
    )

    report = reconstruct_stage_b_provenance(
        splits_dir,
        tmp_path / "provenance",
        source_specs=[source],
    )

    assert report["annotations"][0]["status"] == "resolved"
    assert report["annotations"][0]["category_id"] == 42
    assert report["annotations"][0]["category_name"] == "Pothole"


def test_output_inside_dataset_is_rejected_without_mutation(tmp_path: Path) -> None:
    splits_dir = _write_splits(
        tmp_path / "splits",
        train_images=[(1, "image.jpg", b"image")],
        train_annotations=[],
    )
    before = _tree_hashes(splits_dir)

    with pytest.raises(ValueError, match="must not be inside the dataset"):
        reconstruct_stage_b_provenance(
            splits_dir,
            splits_dir / "provenance",
            source_specs=[],
        )

    assert _tree_hashes(splits_dir) == before
    assert not (splits_dir / "provenance").exists()


def test_cli_reports_unavailable_default_sources(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root = tmp_path / "data"
    _write_splits(
        data_root / "splits",
        train_images=[(1, "image.jpg", b"image")],
        train_annotations=[],
    )

    exit_code = main(
        [
            "--data-root",
            str(data_root),
            "--output-dir",
            str(tmp_path / "provenance"),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Stage-B read-only provenance reconstruction completed" in captured.out
    assert "resolved images: 0/1" in captured.out
    report = json.loads(
        (tmp_path / "provenance" / "provenance_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["source_discovery"]["available_catalogs"] == 0
    assert report["source_discovery"]["missing_expected_sources"] == [
        "kaggle_road_damage_rome_sacrofano",
        "pothole_mix_manually_classified",
        "rdd_dataset_11_v2",
    ]


def _write_splits(
    root: Path,
    *,
    train_images: list[tuple[int, str, bytes]],
    train_annotations: list[dict],
    categories: list[dict] | None = None,
) -> Path:
    categories = categories or [
        {"id": 0, "name": "Pothole", "supercategory": "damage"},
        {"id": 1, "name": "Manhole", "supercategory": "damage"},
    ]
    for split in ("train", "val", "test"):
        split_dir = root / split
        images_dir = split_dir / "images"
        images_dir.mkdir(parents=True)
        image_rows = []
        if split == "train":
            for image_id, file_name, payload in train_images:
                (images_dir / file_name).write_bytes(payload)
                image_rows.append(
                    {
                        "id": image_id,
                        "file_name": file_name,
                        "width": 20,
                        "height": 20,
                    }
                )
        coco = {
            "images": image_rows,
            "annotations": train_annotations if split == "train" else [],
            "categories": categories,
        }
        (split_dir / "annotations.json").write_text(
            json.dumps(coco),
            encoding="utf-8",
        )
    return root


def _write_source(
    root: Path,
    *,
    source_dataset: str,
    source_version: str,
    image_id: int,
    file_name: str,
    image_bytes: bytes,
    annotation: dict,
    category_name: str,
    original_annotation_type: str = "coco_polygon",
    geometry_transformed: bool = False,
) -> SourceSpec:
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    (images_dir / file_name).write_bytes(image_bytes)
    coco_path = root / "annotations.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": image_id,
                        "file_name": file_name,
                        "width": 20,
                        "height": 20,
                    }
                ],
                "annotations": [annotation],
                "categories": [
                    {
                        "id": annotation["category_id"],
                        "name": category_name,
                        "supercategory": "damage",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return SourceSpec(
        dataset=source_dataset,
        version=source_version,
        coco_path=coco_path,
        images_dir=images_dir,
        preparation_method="fixture",
        original_annotation_type=original_annotation_type,
        geometry_transformed=geometry_transformed,
        licence_reference=None,
    )


def _annotation(
    annotation_id: int,
    image_id: int,
    category_id: int,
    bbox: list[float],
) -> dict:
    x, y, width, height = bbox
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": [
            [
                x,
                y,
                x + width,
                y,
                x + width,
                y + height,
                x,
                y + height,
            ]
        ],
        "bbox": bbox,
        "area": width * height,
        "iscrowd": 0,
    }


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
