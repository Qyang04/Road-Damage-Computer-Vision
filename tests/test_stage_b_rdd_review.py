"""Tests for the read-only Stage-B RDD nonrectangular review gallery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2  # type: ignore[reportMissingImports]
import numpy as np
import pytest  # type: ignore[reportMissingImports]

from scripts.generate_stage_b_rdd_review_gallery import main
from src.data.stage_b_rdd_review import generate_stage_b_rdd_review_gallery


RDD = "rdd_dataset_11_v2"
POTHOLE_MIX = "pothole_mix_manually_classified"
NONRECT_REASON = "rdd_non_rectangular_pending_human_review"


def test_gallery_is_class_stratified_deterministic_and_read_only(
    tmp_path: Path,
) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )
    before = _tree_hashes(splits_dir)

    first = generate_stage_b_rdd_review_gallery(
        splits_dir=splits_dir,
        quarantine_manifest_path=quarantine_path,
        provenance_report_path=provenance_path,
        output_dir=tmp_path / "review_a",
        samples_per_class=2,
        seed=42,
    )
    second = generate_stage_b_rdd_review_gallery(
        splits_dir=splits_dir,
        quarantine_manifest_path=quarantine_path,
        provenance_report_path=provenance_path,
        output_dir=tmp_path / "review_b",
        samples_per_class=2,
        seed=42,
    )

    assert _tree_hashes(splits_dir) == before
    assert first == second
    assert first["schema_version"] == "1.0"
    assert first["mode"] == "read_only_rdd_candidate_review_gallery"
    assert first["selection"] == {
        "candidate_reason": NONRECT_REASON,
        "diagnostic_only": True,
        "samples_per_class": 2,
        "seed": 42,
        "strategy": "class_stratified_split_coverage_then_flag_balance",
    }
    assert first["summary"] == {
        "candidate_annotations": 6,
        "candidate_classes": 3,
        "previews": 6,
        "review_status": "pending",
        "sampled_annotations_authorized_for_retention": 0,
        "training_dataset_ready": False,
        "unsampled_annotations_authorized_for_retention": 0,
    }
    assert first["eligible_by_class"] == {
        "Alligator Crack": 2,
        "Patch": 2,
        "Pothole": 2,
    }
    assert {
        sample["category_name"] for sample in first["samples"]
    } == {"Alligator Crack", "Patch", "Pothole"}
    assert all(sample["review_status"] == "pending" for sample in first["samples"])
    assert all(sample["source_dataset"] == RDD for sample in first["samples"])
    assert all(
        sample["provenance"]["original_annotation_id"] is not None
        for sample in first["samples"]
    )
    assert all(
        sample["reason"] == NONRECT_REASON for sample in first["samples"]
    )
    assert all(
        "exact_bbox_rectangle" not in sample["geometry_flags"]
        and "near_bbox_rectangle" not in sample["geometry_flags"]
        for sample in first["samples"]
    )
    for sample in first["samples"]:
        preview_a = tmp_path / "review_a" / sample["preview"]
        preview_b = tmp_path / "review_b" / sample["preview"]
        assert preview_a.is_file()
        assert preview_a.read_bytes() == preview_b.read_bytes()
        assert _sha256(preview_a) == sample["preview_sha256"]

    assert not list((tmp_path / "review_a").rglob("annotations.json"))
    assert not list((tmp_path / "review_a").rglob("dataset.yaml"))
    summary = (tmp_path / "review_a" / "summary.md").read_text(encoding="utf-8")
    assert "No dataset file was rewritten, moved, quarantined, or deleted." in summary
    assert "do not authorize retention" in summary
    assert (tmp_path / "review_a" / "manifest.json").is_file()


def test_stale_current_split_is_rejected_without_output(tmp_path: Path) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )
    annotation_path = splits_dir / "train" / "annotations.json"
    annotation_path.write_text(
        annotation_path.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="current split SHA-256 differs"):
        generate_stage_b_rdd_review_gallery(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            provenance_report_path=provenance_path,
            output_dir=tmp_path / "review",
        )

    assert not (tmp_path / "review").exists()


def test_wrong_provenance_report_is_rejected_without_output(tmp_path: Path) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["annotations"][0]["source"]["original_annotation_id"] = 999
    provenance_path.write_text(
        json.dumps(provenance, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match the R3 evidence SHA-256"):
        generate_stage_b_rdd_review_gallery(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            provenance_report_path=provenance_path,
            output_dir=tmp_path / "review",
        )

    assert not (tmp_path / "review").exists()


def test_incomplete_or_inconsistent_r3_decisions_are_rejected(
    tmp_path: Path,
) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )
    quarantine = json.loads(quarantine_path.read_text(encoding="utf-8"))
    quarantine["decisions"].pop()
    quarantine_path.write_text(
        json.dumps(quarantine, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="R3 decision keys do not match"):
        generate_stage_b_rdd_review_gallery(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            provenance_report_path=provenance_path,
            output_dir=tmp_path / "review",
        )


def test_output_must_be_new_and_outside_dataset(tmp_path: Path) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )

    with pytest.raises(ValueError, match="must not be inside the dataset"):
        generate_stage_b_rdd_review_gallery(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            provenance_report_path=provenance_path,
            output_dir=splits_dir / "review",
        )
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        generate_stage_b_rdd_review_gallery(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            provenance_report_path=provenance_path,
            output_dir=existing,
        )


def test_missing_selected_image_aborts_atomic_publication(tmp_path: Path) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )
    (splits_dir / "train" / "images" / "train_1.png").unlink()

    with pytest.raises(FileNotFoundError, match="Missing selected image"):
        generate_stage_b_rdd_review_gallery(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            provenance_report_path=provenance_path,
            output_dir=tmp_path / "review",
            samples_per_class=10,
        )

    assert not (tmp_path / "review").exists()


def test_cli_publishes_expected_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    splits_dir, inputs, records = _write_fixture(tmp_path / "splits")
    provenance_path = _write_provenance(tmp_path / "provenance.json", inputs, records)
    quarantine_path = _write_quarantine(
        tmp_path / "quarantine.json",
        inputs,
        records,
        provenance_path,
    )
    output_dir = tmp_path / "review"

    exit_code = main(
        [
            "--splits-dir",
            str(splits_dir),
            "--quarantine-manifest",
            str(quarantine_path),
            "--provenance-report",
            str(provenance_path),
            "--output-dir",
            str(output_dir),
            "--samples-per-class",
            "1",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Stage-B RDD read-only review gallery completed" in captured.out
    assert "Candidates: 6; previews: 3" in captured.out
    assert "Training dataset ready: NO" in captured.out
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "summary.md").is_file()


def _write_fixture(
    root: Path,
) -> tuple[Path, list[dict], list[dict]]:
    categories = [
        {"id": 0, "name": "Pothole"},
        {"id": 1, "name": "Patch"},
        {"id": 2, "name": "Alligator Crack"},
    ]
    definitions = {
        "train": [
            (1, 0, RDD, NONRECT_REASON, []),
            (2, 1, RDD, NONRECT_REASON, ["four_vertex_polygon"]),
            (3, 0, RDD, "rdd_rectangle_like_mask", ["exact_bbox_rectangle"]),
            (
                4,
                0,
                POTHOLE_MIX,
                "pothole_mix_instance_definition_not_frozen",
                [],
            ),
        ],
        "val": [
            (1, 0, RDD, NONRECT_REASON, ["low_bbox_coverage"]),
            (2, 2, RDD, NONRECT_REASON, ["multipart_segmentation"]),
        ],
        "test": [
            (1, 1, RDD, NONRECT_REASON, []),
            (2, 2, RDD, NONRECT_REASON, []),
        ],
    }
    records = []
    inputs = []
    for split, items in definitions.items():
        split_dir = root / split
        images_dir = split_dir / "images"
        images_dir.mkdir(parents=True)
        images = []
        annotations = []
        for annotation_id, category_id, source, reason, flags in items:
            image_id = annotation_id
            file_name = f"{split}_{annotation_id}.png"
            images.append(
                {
                    "id": image_id,
                    "file_name": file_name,
                    "width": 32,
                    "height": 24,
                }
            )
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [2, 2, 16, 14],
                    "area": 90,
                    "iscrowd": 0,
                    "segmentation": [[2, 2, 17, 3, 14, 14, 8, 16, 3, 10]],
                }
            )
            pixels = np.full((24, 32, 3), 70 + annotation_id, dtype=np.uint8)
            assert cv2.imwrite(str(images_dir / file_name), pixels)
            records.append(
                {
                    "split": split,
                    "annotation_id": annotation_id,
                    "image_id": image_id,
                    "file_name": file_name,
                    "category_id": category_id,
                    "category_name": categories[category_id]["name"],
                    "source_dataset": source,
                    "reason": reason,
                    "geometry_flags": flags,
                    "image_flags": (
                        ["over_query_capacity"]
                        if split == "test" and annotation_id == 2
                        else []
                    ),
                }
            )
        payload = {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        annotation_path = split_dir / "annotations.json"
        annotation_path.write_text(
            json.dumps(payload, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        inputs.append(
            {
                "split": split,
                "path": f"{split}/annotations.json",
                "sha256": _sha256(annotation_path),
                "images": len(images),
                "annotations": len(annotations),
            }
        )
    return root, inputs, records


def _write_provenance(
    path: Path,
    inputs: list[dict],
    records: list[dict],
) -> Path:
    annotations = []
    for record in records:
        annotations.append(
            {
                "split": record["split"],
                "annotation_id": record["annotation_id"],
                "image_id": record["image_id"],
                "category_id": record["category_id"],
                "category_name": record["category_name"],
                "status": "resolved",
                "confidence": "high",
                "evidence": [
                    "sha256_exact_file_bytes",
                    "canonical_class_plus_exact_geometry",
                ],
                "reason": None,
                "source": {
                    "dataset": record["source_dataset"],
                    "version": "v2",
                    "catalogue_id": "fixture",
                    "original_image_id": record["image_id"] + 100,
                    "original_file_name": f"source_{record['file_name']}",
                    "preparation_method": "fixture",
                    "original_annotation_type": "coco_polygon",
                    "geometry_transformed": False,
                    "licence_or_citation_reference": "fixture licence",
                    "original_annotation_id": record["annotation_id"] + 1000,
                    "derived_annotation_id": None,
                    "annotation_id_semantics": "original",
                },
            }
        )
    report = {
        "schema_version": "1.0",
        "mode": "read_only_provenance_reconstruction",
        "inputs": inputs,
        "annotations": annotations,
    }
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _write_quarantine(
    path: Path,
    inputs: list[dict],
    records: list[dict],
    provenance_path: Path,
) -> Path:
    decisions = []
    counts = {"retained": 0, "quarantined": 0, "rejected": 0}
    for record in records:
        disposition = "quarantined"
        counts[disposition] += 1
        decisions.append(
            {
                "split": record["split"],
                "annotation_id": record["annotation_id"],
                "image_id": record["image_id"],
                "file_name": record["file_name"],
                "category_id": record["category_id"],
                "category_name": record["category_name"],
                "source_dataset": record["source_dataset"],
                "provenance_status": "resolved",
                "provenance_confidence": "high",
                "disposition": disposition,
                "reasons": [record["reason"]],
                "geometry_flags": record["geometry_flags"],
                "image_flags": record["image_flags"],
                "evidence_flags": [
                    *record["geometry_flags"],
                    *(
                        ["image_over_query_capacity"]
                        if "over_query_capacity" in record["image_flags"]
                        else []
                    ),
                ],
            }
        )
    report = {
        "schema_version": "1.0",
        "mode": "read_only_quarantine_dry_run",
        "inputs": inputs,
        "upstream_evidence": {
            "r2_provenance": {
                "path": str(provenance_path.resolve()),
                "sha256": _sha256(provenance_path),
            }
        },
        "summary": {
            "annotations_total": len(decisions),
            **counts,
            "training_dataset_ready": False,
        },
        "decisions": decisions,
        "read_only": {
            "annotations_deleted": 0,
            "annotations_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_deleted": 0,
            "images_moved": 0,
        },
    }
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
