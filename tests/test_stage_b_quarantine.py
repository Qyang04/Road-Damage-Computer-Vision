"""Tests for the read-only Stage-B R3 quarantine dry run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]

from scripts.build_stage_b_quarantine_manifest import main
from src.data.stage_b_quarantine import build_stage_b_quarantine_manifest


KAGGLE = "kaggle_road_damage_rome_sacrofano"
POTHOLE_MIX = "pothole_mix_manually_classified"
RDD = "rdd_dataset_11_v2"


def test_dry_run_classifies_every_annotation_without_mutating_splits(
    tmp_path: Path,
) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[
            _annotation(1, 10, 0),
            _annotation(2, 10, 0),
            _annotation(3, 10, 1),
            _annotation(4, 10, 1),
            _annotation(5, 10, 2),
            _annotation(6, 10, 2),
            _annotation(7, 10, 2),
        ],
    )
    provenance = _provenance_report(
        split_input,
        [
            _provenance_annotation(1, 10, 0, "Pothole", KAGGLE),
            _provenance_annotation(2, 10, 0, "Pothole", POTHOLE_MIX),
            _provenance_annotation(3, 10, 1, "Patch", RDD),
            _provenance_annotation(4, 10, 1, "Patch", RDD),
            _provenance_annotation(5, 10, 2, "Alligator Crack", RDD),
            _provenance_annotation(6, 10, 2, "Alligator Crack", RDD),
            _provenance_annotation(
                7,
                10,
                2,
                "Alligator Crack",
                None,
                status="unresolved",
            ),
        ],
    )
    audit = _audit_report(
        split_input,
        findings=[
            _finding(1, 10, 0, "Pothole", ["exact_bbox_rectangle"]),
            _finding(3, 10, 1, "Patch", ["near_bbox_rectangle"]),
            _finding(5, 10, 2, "Alligator Crack", ["self_intersecting_polygon"]),
            _finding(6, 10, 2, "Alligator Crack", ["four_vertex_polygon"]),
        ],
        suspicious_images=[
            {
                "split": "train",
                "image_id": 10,
                "file_name": "img.jpg",
                "instances": 101,
                "codes": ["over_query_capacity"],
            }
        ],
    )
    audit_path = _write_json(tmp_path / "audit.json", audit)
    provenance_path = _write_json(tmp_path / "provenance.json", provenance)
    before = _tree_hashes(splits_dir)

    report = build_stage_b_quarantine_manifest(
        splits_dir=splits_dir,
        audit_report_path=audit_path,
        provenance_report_path=provenance_path,
        output_dir=tmp_path / "quarantine",
    )

    assert _tree_hashes(splits_dir) == before
    assert report["schema_version"] == "1.0"
    assert report["mode"] == "read_only_quarantine_dry_run"
    assert report["summary"] == {
        "annotations_total": 7,
        "classification_complete": True,
        "human_review_required": True,
        "quarantined": 6,
        "rejected": 1,
        "retained": 0,
        "r3_exit_gate_passed": True,
        "training_dataset_ready": False,
    }
    decisions = {item["annotation_id"]: item for item in report["decisions"]}
    assert decisions[1]["disposition"] == "rejected"
    assert decisions[1]["reasons"][0] == (
        "kaggle_box_derived_annotation_not_instance_mask"
    )
    assert decisions[2]["reasons"][0] == (
        "pothole_mix_instance_definition_not_frozen"
    )
    assert decisions[3]["reasons"][0] == "rdd_rectangle_like_mask"
    assert decisions[4]["reasons"][0] == (
        "rdd_non_rectangular_pending_human_review"
    )
    assert decisions[5]["reasons"][0] == "invalid_geometry"
    assert decisions[6]["reasons"][0] == (
        "rdd_non_rectangular_pending_human_review"
    )
    assert decisions[7]["reasons"][0] == "unresolved_or_unknown_provenance"
    assert "image_over_query_capacity" in decisions[2]["evidence_flags"]
    assert decisions[1]["geometry_flags"] == ["exact_bbox_rectangle"]
    assert report["read_only"] == {
        "annotations_deleted": 0,
        "annotations_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_deleted": 0,
        "images_moved": 0,
    }
    assert report["upstream_evidence"]["r2_formal_exit_gate_passed"] is False
    assert report["upstream_evidence"]["r2_metadata_gap_acknowledged"] is True
    assert report["breakdowns"]["by_source"][KAGGLE] == {
        "quarantined": 0,
        "rejected": 1,
        "retained": 0,
    }

    output_dir = tmp_path / "quarantine"
    assert json.loads(
        (output_dir / "quarantine_manifest.json").read_text(encoding="utf-8")
    ) == report
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")
    assert "No dataset file was rewritten, moved, or deleted." in summary
    assert "does not approve a training dataset" in summary


def test_mismatched_evidence_inputs_are_rejected_before_output(
    tmp_path: Path,
) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[_annotation(1, 10, 0)],
    )
    audit = _audit_report(split_input)
    provenance_input = {**split_input, "sha256": "0" * 64}
    provenance = _provenance_report(
        provenance_input,
        [_provenance_annotation(1, 10, 0, "Pothole", RDD)],
    )

    with pytest.raises(ValueError, match="R1 and R2 split evidence differs"):
        build_stage_b_quarantine_manifest(
            splits_dir=splits_dir,
            audit_report_path=_write_json(tmp_path / "audit.json", audit),
            provenance_report_path=_write_json(
                tmp_path / "provenance.json",
                provenance,
            ),
            output_dir=tmp_path / "quarantine",
        )

    assert not (tmp_path / "quarantine").exists()


def test_current_split_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[_annotation(1, 10, 0)],
    )
    audit_path = _write_json(
        tmp_path / "audit.json",
        _audit_report(split_input),
    )
    provenance_path = _write_json(
        tmp_path / "provenance.json",
        _provenance_report(
            split_input,
            [_provenance_annotation(1, 10, 0, "Pothole", RDD)],
        ),
    )
    annotation_path = splits_dir / "train" / "annotations.json"
    annotation_path.write_text(
        annotation_path.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="current split SHA-256 differs"):
        build_stage_b_quarantine_manifest(
            splits_dir=splits_dir,
            audit_report_path=audit_path,
            provenance_report_path=provenance_path,
            output_dir=tmp_path / "quarantine",
        )


def test_incomplete_audit_findings_are_rejected(tmp_path: Path) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[_annotation(1, 10, 0)],
    )
    audit = _audit_report(split_input)
    audit["totals"]["exact_bbox_rectangles"] = 1

    with pytest.raises(ValueError, match="do not account for exact_bbox_rectangles"):
        build_stage_b_quarantine_manifest(
            splits_dir=splits_dir,
            audit_report_path=_write_json(tmp_path / "audit.json", audit),
            provenance_report_path=_write_json(
                tmp_path / "provenance.json",
                _provenance_report(
                    split_input,
                    [_provenance_annotation(1, 10, 0, "Pothole", RDD)],
                ),
            ),
            output_dir=tmp_path / "quarantine",
        )


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ("duplicate_provenance", "duplicate R2 annotation key"),
        ("missing_provenance", "R2 annotation keys do not match current COCO annotations"),
        ("unknown_audit_finding", "R1 finding references unknown annotation"),
    ],
)
def test_inconsistent_annotation_evidence_is_rejected(
    tmp_path: Path,
    scenario: str,
    message: str,
) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[_annotation(1, 10, 0)],
    )
    valid_provenance = _provenance_annotation(1, 10, 0, "Pothole", RDD)
    provenance_records = {
        "duplicate_provenance": [valid_provenance, dict(valid_provenance)],
        "missing_provenance": [],
        "unknown_audit_finding": [valid_provenance],
    }[scenario]
    findings = (
        [_finding(999, 10, 0, "Pothole", ["exact_bbox_rectangle"])]
        if scenario == "unknown_audit_finding"
        else []
    )

    with pytest.raises(ValueError, match=message):
        build_stage_b_quarantine_manifest(
            splits_dir=splits_dir,
            audit_report_path=_write_json(
                tmp_path / "audit.json",
                _audit_report(split_input, findings=findings),
            ),
            provenance_report_path=_write_json(
                tmp_path / "provenance.json",
                _provenance_report(split_input, provenance_records),
            ),
            output_dir=tmp_path / "quarantine",
        )


def test_output_must_be_new_and_outside_dataset(tmp_path: Path) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[_annotation(1, 10, 0)],
    )
    audit_path = _write_json(tmp_path / "audit.json", _audit_report(split_input))
    provenance_path = _write_json(
        tmp_path / "provenance.json",
        _provenance_report(
            split_input,
            [_provenance_annotation(1, 10, 0, "Pothole", RDD)],
        ),
    )

    with pytest.raises(ValueError, match="must not be inside the dataset"):
        build_stage_b_quarantine_manifest(
            splits_dir=splits_dir,
            audit_report_path=audit_path,
            provenance_report_path=provenance_path,
            output_dir=splits_dir / "quarantine",
        )
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        build_stage_b_quarantine_manifest(
            splits_dir=splits_dir,
            audit_report_path=audit_path,
            provenance_report_path=provenance_path,
            output_dir=existing,
        )


def test_cli_publishes_dry_run_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    splits_dir, split_input = _write_split(
        tmp_path / "splits",
        annotations=[_annotation(1, 10, 0)],
    )
    audit_path = _write_json(tmp_path / "audit.json", _audit_report(split_input))
    provenance_path = _write_json(
        tmp_path / "provenance.json",
        _provenance_report(
            split_input,
            [_provenance_annotation(1, 10, 0, "Pothole", KAGGLE)],
        ),
    )
    output_dir = tmp_path / "quarantine"

    exit_code = main(
        [
            "--splits-dir",
            str(splits_dir),
            "--audit-report",
            str(audit_path),
            "--provenance-report",
            str(provenance_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Stage-B R3 read-only quarantine dry run completed" in captured.out
    assert "retained: 0; quarantined: 0; rejected: 1" in captured.out
    assert (output_dir / "quarantine_manifest.json").is_file()
    assert (output_dir / "summary.md").is_file()


def _write_split(
    root: Path,
    *,
    annotations: list[dict],
) -> tuple[Path, dict]:
    split_dir = root / "train"
    (split_dir / "images").mkdir(parents=True)
    payload = {
        "images": [
            {"id": 10, "file_name": "img.jpg", "width": 64, "height": 64}
        ],
        "annotations": annotations,
        "categories": [
            {"id": 0, "name": "Pothole"},
            {"id": 1, "name": "Patch"},
            {"id": 2, "name": "Alligator Crack"},
        ],
    }
    annotation_path = split_dir / "annotations.json"
    annotation_path.write_text(
        json.dumps(payload, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return root, {
        "split": "train",
        "path": "train/annotations.json",
        "sha256": _sha256(annotation_path),
        "images": 1,
        "annotations": len(annotations),
    }


def _annotation(annotation_id: int, image_id: int, category_id: int) -> dict:
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [1, 1, 10, 10],
        "area": 100,
        "iscrowd": 0,
        "segmentation": [[1, 1, 11, 1, 11, 11, 1, 11]],
    }


def _provenance_annotation(
    annotation_id: int,
    image_id: int,
    category_id: int,
    category_name: str,
    source_dataset: str | None,
    *,
    status: str = "resolved",
) -> dict:
    record = {
        "split": "train",
        "annotation_id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "category_name": category_name,
        "status": status,
        "confidence": "high" if status == "resolved" else "none",
        "evidence": ["sha256_exact_file_bytes"] if status == "resolved" else [],
        "reason": None if status == "resolved" else "source_image_unresolved",
    }
    if source_dataset is not None:
        record["source"] = {
            "dataset": source_dataset,
            "version": "test",
            "original_annotation_id": annotation_id,
        }
    return record


def _provenance_report(split_input: dict, annotations: list[dict]) -> dict:
    resolved = sum(item["status"] == "resolved" for item in annotations)
    return {
        "schema_version": "1.0",
        "mode": "read_only_provenance_reconstruction",
        "inputs": [split_input],
        "summary": {
            "annotations_total": len(annotations),
            "annotations_resolved": resolved,
            "annotations_ambiguous": 0,
            "annotations_unresolved": len(annotations) - resolved,
            "r2_exit_gate_passed": False,
        },
        "exit_gate": {
            "passed": False,
            "all_annotations_resolved": resolved == len(annotations),
            "source_metadata_complete": False,
        },
        "annotations": annotations,
    }


def _audit_report(
    split_input: dict,
    *,
    findings: list[dict] | None = None,
    suspicious_images: list[dict] | None = None,
) -> dict:
    audit_input = {
        "split": split_input["split"],
        "path": split_input["path"],
        "sha256": split_input["sha256"],
        "image_count": split_input["images"],
        "annotation_count": split_input["annotations"],
    }
    selected_findings = findings or []
    code_sets = [set(item["codes"]) for item in selected_findings]
    invalid_polygon_codes = {
        "invalid_polygon_structure",
        "non_finite_coordinate",
        "non_numeric_coordinate",
        "odd_coordinate_count",
        "out_of_frame_coordinate",
        "self_intersecting_polygon",
        "too_few_vertices",
        "zero_area_polygon",
    }
    totals = {
        "annotations": split_input["annotations"],
        "empty_segmentations": sum(
            "empty_segmentation" in codes for codes in code_sets
        ),
        "exact_bbox_rectangles": sum(
            "exact_bbox_rectangle" in codes for codes in code_sets
        ),
        "four_vertex_annotations": sum(
            "four_vertex_polygon" in codes for codes in code_sets
        ),
        "invalid_bbox_annotations": sum(
            "invalid_bbox" in codes for codes in code_sets
        ),
        "invalid_polygon_annotations": sum(
            bool(codes.intersection(invalid_polygon_codes)) for codes in code_sets
        ),
        "low_coverage_annotations": sum(
            "low_bbox_coverage" in codes for codes in code_sets
        ),
        "multipart_annotations": sum(
            "multipart_segmentation" in codes for codes in code_sets
        ),
        "near_bbox_rectangles": sum(
            "near_bbox_rectangle" in codes for codes in code_sets
        ),
        "rle_annotations": sum(
            "rle_segmentation" in codes for codes in code_sets
        ),
        "unsupported_segmentations": sum(
            "unsupported_segmentation" in codes for codes in code_sets
        ),
    }
    return {
        "schema_version": "1.0",
        "algorithm": {"query_capacity": 100},
        "inputs": [audit_input],
        "totals": totals,
        "suspicious_annotations": selected_findings,
        "suspicious_images": suspicious_images or [],
        "read_only": {
            "annotations_rewritten": 0,
            "annotations_deleted": 0,
            "images_rewritten": 0,
            "images_deleted": 0,
        },
    }


def _finding(
    annotation_id: int,
    image_id: int,
    category_id: int,
    category_name: str,
    codes: list[str],
) -> dict:
    return {
        "split": "train",
        "annotation_id": annotation_id,
        "image_id": image_id,
        "file_name": "img.jpg",
        "category_id": category_id,
        "category_name": category_name,
        "codes": codes,
        "canonical_vertex_count": 4,
        "coverage_ratio": 1.0,
    }


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
