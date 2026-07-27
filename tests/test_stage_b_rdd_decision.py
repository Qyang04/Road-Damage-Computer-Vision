"""Tests for recording the reviewed Stage-B RDD source/class policy."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]

from scripts.record_stage_b_rdd_decision import main
from src.data.stage_b_rdd_decision import record_stage_b_rdd_decision


RDD = "rdd_dataset_11_v2"
KAGGLE = "kaggle_road_damage_rome_sacrofano"
POTHOLE_MIX = "pothole_mix_manually_classified"


def test_decision_is_evidence_bound_complete_and_read_only(tmp_path: Path) -> None:
    splits_dir, quarantine_path, review_path, archive_path = _write_evidence(tmp_path)
    before = _tree_hashes(tmp_path / "evidence")
    splits_before = _tree_hashes(splits_dir)

    report = record_stage_b_rdd_decision(
        splits_dir=splits_dir,
        quarantine_manifest_path=quarantine_path,
        review_manifest_path=review_path,
        review_archive_path=archive_path,
        review_archive_sha256=_sha256(archive_path),
        output_dir=tmp_path / "decision",
    )

    assert _tree_hashes(tmp_path / "evidence") == before
    assert _tree_hashes(splits_dir) == splits_before
    assert report["schema_version"] == "1.0"
    assert report["mode"] == "read_only_rdd_source_class_decision"
    assert report["summary"] == {
        "annotations_total": 7,
        "changed_to_rejected": 3,
        "quarantined": 3,
        "rdd_decision_gate_passed": True,
        "rejected": 4,
        "retained": 0,
        "training_dataset_ready": False,
    }
    assert report["review_evidence"]["archive_sha256"] == _sha256(archive_path)
    assert report["class_policy"] == {
        "Alligator Crack": {
            "disposition": "rejected",
            "reason": (
                "rdd_alligator_coarse_regions_failed_pixel_boundary_review"
            ),
            "review_finding": (
                "All reviewed masks were coarse road regions rather than "
                "crack-boundary instance masks."
            ),
            "reviewed_samples": 1,
        },
        "Patch": {
            "disposition": "quarantined",
            "reason": (
                "rdd_patch_mixed_quality_requires_exhaustive_review_or_reannotation"
            ),
            "review_finding": (
                "Reviewed masks were mixed; plausible examples were still coarse "
                "and do not justify source-wide retention."
            ),
            "reviewed_samples": 1,
        },
        "Pothole": {
            "disposition": "rejected",
            "reason": (
                "rdd_pothole_masks_failed_instance_boundary_review"
            ),
            "review_finding": (
                "All reviewed masks were ambiguous surface marks or coarse "
                "quadrilaterals rather than defensible pothole masks."
            ),
            "reviewed_samples": 1,
        },
    }
    decisions = {
        (item["source_dataset"], item["category_name"], item["annotation_id"]): item
        for item in report["decisions"]
    }
    assert decisions[(RDD, "Pothole", 3)]["disposition"] == "rejected"
    assert decisions[(RDD, "Pothole", 4)]["disposition"] == "rejected"
    assert decisions[(RDD, "Alligator Crack", 5)]["disposition"] == "rejected"
    assert decisions[(RDD, "Patch", 6)]["disposition"] == "quarantined"
    assert decisions[(RDD, "Patch", 7)]["disposition"] == "quarantined"
    assert decisions[(KAGGLE, "Pothole", 1)]["reasons"] == [
        "kaggle_box_derived_annotation_not_instance_mask"
    ]
    assert decisions[(POTHOLE_MIX, "Pothole", 2)]["reasons"] == [
        "pothole_mix_instance_definition_not_frozen"
    ]
    assert all(
        item["reasons"][-1] == report["class_policy"][item["category_name"]]["reason"]
        for item in report["decisions"]
        if item["source_dataset"] == RDD
    )
    assert report["read_only"] == {
        "annotations_deleted": 0,
        "annotations_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_deleted": 0,
        "images_moved": 0,
    }
    assert (tmp_path / "decision" / "rdd_decision_manifest.json").is_file()
    summary = (tmp_path / "decision" / "summary.md").read_text(encoding="utf-8")
    assert "RDD Pothole" in summary
    assert "REJECTED" in summary
    assert "RDD Patch" in summary
    assert "QUARANTINED" in summary
    assert "Pothole-Mix remains unresolved" in summary
    assert not list((tmp_path / "decision").rglob("annotations.json"))
    assert not list((tmp_path / "decision").rglob("dataset.yaml"))


def test_stale_or_wrong_review_evidence_is_rejected_atomically(
    tmp_path: Path,
) -> None:
    splits_dir, quarantine_path, review_path, archive_path = _write_evidence(tmp_path)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["evidence"]["r3_quarantine"]["sha256"] = "0" * 64
    review_path.write_text(
        json.dumps(review, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_review_archive(review_path.parent, archive_path)

    with pytest.raises(ValueError, match="does not match the R3 manifest"):
        record_stage_b_rdd_decision(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            review_manifest_path=review_path,
            review_archive_path=archive_path,
            review_archive_sha256=_sha256(archive_path),
            output_dir=tmp_path / "decision",
        )

    assert not (tmp_path / "decision").exists()


def test_incomplete_class_review_is_rejected_atomically(tmp_path: Path) -> None:
    splits_dir, quarantine_path, review_path, archive_path = _write_evidence(tmp_path)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["samples"] = [
        item
        for item in review["samples"]
        if item["category_name"] != "Patch"
    ]
    review["summary"]["previews"] = 2
    review_path.write_text(
        json.dumps(review, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_review_archive(review_path.parent, archive_path)

    with pytest.raises(ValueError, match="has no reviewed sample"):
        record_stage_b_rdd_decision(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            review_manifest_path=review_path,
            review_archive_path=archive_path,
            review_archive_sha256=_sha256(archive_path),
            output_dir=tmp_path / "decision",
        )

    assert not (tmp_path / "decision").exists()


def test_invalid_archive_hash_and_existing_output_are_rejected(
    tmp_path: Path,
) -> None:
    splits_dir, quarantine_path, review_path, archive_path = _write_evidence(tmp_path)

    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        record_stage_b_rdd_decision(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            review_manifest_path=review_path,
            review_archive_path=archive_path,
            review_archive_sha256="not-a-sha",
            output_dir=tmp_path / "decision",
        )

    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        record_stage_b_rdd_decision(
            splits_dir=splits_dir,
            quarantine_manifest_path=quarantine_path,
            review_manifest_path=review_path,
            review_archive_path=archive_path,
            review_archive_sha256=_sha256(archive_path),
            output_dir=output_dir,
        )


def test_cli_publishes_expected_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    splits_dir, quarantine_path, review_path, archive_path = _write_evidence(tmp_path)
    output_dir = tmp_path / "decision"

    exit_code = main(
        [
            "--quarantine-manifest",
            str(quarantine_path),
            "--splits-dir",
            str(splits_dir),
            "--review-manifest",
            str(review_path),
            "--review-archive",
            str(archive_path),
            "--review-archive-sha256",
            _sha256(archive_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Stage-B RDD source/class decision recorded" in captured.out
    assert "changed to rejected: 3" in captured.out
    assert "Training dataset ready: NO" in captured.out
    assert (output_dir / "rdd_decision_manifest.json").is_file()
    assert (output_dir / "summary.md").is_file()


def _write_evidence(root: Path) -> tuple[Path, Path, Path, Path]:
    evidence_dir = root / "evidence"
    evidence_dir.mkdir()
    splits_dir = root / "splits"
    split_dir = splits_dir / "train"
    split_dir.mkdir(parents=True)
    split_path = split_dir / "annotations.json"
    split_path.write_text('{"fixture": true}\n', encoding="utf-8")
    inputs = [
        {
            "split": "train",
            "path": "train/annotations.json",
            "sha256": _sha256(split_path),
            "images": 6,
            "annotations": 7,
        }
    ]
    decisions = [
        _decision(
            annotation_id=1,
            source=KAGGLE,
            category="Pothole",
            disposition="rejected",
            reason="kaggle_box_derived_annotation_not_instance_mask",
        ),
        _decision(
            annotation_id=2,
            source=POTHOLE_MIX,
            category="Pothole",
            disposition="quarantined",
            reason="pothole_mix_instance_definition_not_frozen",
        ),
        _decision(
            annotation_id=3,
            source=RDD,
            category="Pothole",
            disposition="quarantined",
            reason="rdd_non_rectangular_pending_human_review",
        ),
        _decision(
            annotation_id=4,
            source=RDD,
            category="Pothole",
            disposition="quarantined",
            reason="rdd_rectangle_like_mask",
        ),
        _decision(
            annotation_id=5,
            source=RDD,
            category="Alligator Crack",
            disposition="quarantined",
            reason="rdd_non_rectangular_pending_human_review",
        ),
        _decision(
            annotation_id=6,
            source=RDD,
            category="Patch",
            disposition="quarantined",
            reason="rdd_non_rectangular_pending_human_review",
        ),
        _decision(
            annotation_id=7,
            source=RDD,
            category="Patch",
            disposition="quarantined",
            reason="rdd_rectangle_like_mask",
        ),
    ]
    quarantine = {
        "schema_version": "1.0",
        "mode": "read_only_quarantine_dry_run",
        "inputs": inputs,
        "summary": {
            "annotations_total": len(decisions),
            "retained": 0,
            "quarantined": 6,
            "rejected": 1,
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
    quarantine_path = evidence_dir / "quarantine_manifest.json"
    quarantine_path.write_text(
        json.dumps(quarantine, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    review_dir = evidence_dir / "review"
    review_dir.mkdir()
    samples = []
    for annotation_id, category in (
        (3, "Pothole"),
        (5, "Alligator Crack"),
        (6, "Patch"),
    ):
        preview = review_dir / f"{annotation_id}.png"
        preview.write_bytes(f"preview-{annotation_id}".encode())
        samples.append(
            {
                "split": "train",
                "annotation_id": annotation_id,
                "image_id": annotation_id,
                "category_name": category,
                "source_dataset": RDD,
                "review_status": "pending",
                "preview": preview.name,
                "preview_sha256": _sha256(preview),
            }
        )
    review = {
        "schema_version": "1.0",
        "mode": "read_only_rdd_candidate_review_gallery",
        "evidence": {
            "r3_quarantine": {
                "path": str(quarantine_path),
                "sha256": _sha256(quarantine_path),
            }
        },
        "inputs": inputs,
        "eligible_by_class": {
            "Alligator Crack": 1,
            "Patch": 1,
            "Pothole": 1,
        },
        "samples": samples,
        "summary": {
            "candidate_annotations": 3,
            "candidate_classes": 3,
            "previews": 3,
            "review_status": "pending",
            "training_dataset_ready": False,
        },
        "read_only": {
            "annotations_accepted": 0,
            "annotations_deleted": 0,
            "annotations_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_deleted": 0,
            "images_moved": 0,
        },
    }
    review_path = review_dir / "manifest.json"
    review_path.write_text(
        json.dumps(review, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    archive_path = evidence_dir / "review.tar.gz"
    _write_review_archive(review_dir, archive_path)
    return splits_dir, quarantine_path, review_path, archive_path


def _decision(
    *,
    annotation_id: int,
    source: str,
    category: str,
    disposition: str,
    reason: str,
) -> dict:
    return {
        "split": "train",
        "annotation_id": annotation_id,
        "image_id": annotation_id,
        "file_name": f"image_{annotation_id}.jpg",
        "category_id": annotation_id,
        "category_name": category,
        "source_dataset": source,
        "provenance_status": "resolved",
        "provenance_confidence": "high",
        "disposition": disposition,
        "reasons": [reason],
        "geometry_flags": [],
        "image_flags": [],
        "evidence_flags": [],
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_review_archive(review_dir: Path, archive_path: Path) -> None:
    if archive_path.exists():
        archive_path.unlink()
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(review_dir, arcname="stage_b_rdd_nonrect_review_v1")


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
