"""Tests for freezing the corrected Stage-B three-class taxonomy."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]

from scripts.record_stage_b_taxonomy_decision import main
from src.data.stage_b_taxonomy_decision import record_stage_b_taxonomy_decision


KAGGLE = "kaggle_road_damage_rome_sacrofano"
POTHOLE_MIX = "pothole_mix_manually_classified"
RDD = "rdd_dataset_11_v2"
FINAL_CLASSES = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)


def test_taxonomy_decision_is_evidence_bound_complete_and_read_only(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    splits_before = _tree_hashes(evidence["splits"])
    evidence_before = _tree_hashes(evidence["root"])

    report = record_stage_b_taxonomy_decision(
        splits_dir=evidence["splits"],
        rdd_decision_manifest_path=evidence["rdd_decision"],
        pothole_mix_audit_report_path=evidence["audit_report"],
        pothole_mix_review_manifest_path=evidence["review_manifest"],
        pothole_mix_review_archive_path=evidence["review_archive"],
        pothole_mix_review_archive_sha256=_sha256(evidence["review_archive"]),
        output_dir=tmp_path / "taxonomy",
    )

    assert _tree_hashes(evidence["splits"]) == splits_before
    assert _tree_hashes(evidence["root"]) == evidence_before
    assert report["schema_version"] == "1.0"
    assert report["mode"] == "read_only_stage_b_taxonomy_decision"
    assert report["final_taxonomy"] == {
        "class_order": list(FINAL_CLASSES),
        "class_ids": {
            "Alligator Crack": 0,
            "Longitudinal Crack": 1,
            "Transverse Crack": 2,
        },
        "removed_classes": ["Pothole", "Manhole", "Patch"],
        "scope_frozen": True,
    }
    assert report["summary"] == {
        "annotations_total": 9,
        "changed_to_rejected": 2,
        "quarantined": 3,
        "r4_exit_gate_passed": False,
        "rejected": 6,
        "retained": 0,
        "taxonomy_scope_frozen": True,
        "training_dataset_ready": False,
    }
    decisions = {
        (item["source_dataset"], item["category_name"], item["annotation_id"]): item
        for item in report["decisions"]
    }
    assert decisions[(POTHOLE_MIX, "Pothole", 6)]["disposition"] == "rejected"
    assert decisions[(RDD, "Patch", 4)]["disposition"] == "rejected"
    assert decisions[(POTHOLE_MIX, "Alligator Crack", 7)]["disposition"] == (
        "quarantined"
    )
    assert decisions[(POTHOLE_MIX, "Longitudinal Crack", 8)]["disposition"] == (
        "quarantined"
    )
    assert decisions[(POTHOLE_MIX, "Transverse Crack", 9)]["disposition"] == (
        "quarantined"
    )
    assert all(
        item["taxonomy_resolution"]["reason"]
        == "class_removed_from_final_instance_segmentation_taxonomy"
        for item in report["decisions"]
        if item["category_name"] in {"Pothole", "Manhole", "Patch"}
    )
    assert report["pothole_mix_scope"]["selected_pairs_by_class"]["Pothole"] == 625
    assert report["pothole_mix_scope"]["excluded_selected_pothole_pairs"] == 625
    assert report["pothole_mix_scope"]["remaining_selected_crack_pairs"] == 391
    assert report["read_only"] == {
        "annotations_deleted": 0,
        "annotations_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_deleted": 0,
        "images_moved": 0,
    }
    output = tmp_path / "taxonomy"
    assert (output / "taxonomy_decision_manifest.json").is_file()
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "Alligator Crack, Longitudinal Crack, Transverse Crack" in summary
    assert "625 selected Pothole image-mask pairs" in summary
    assert "R4 exit gate: NOT PASSED" in summary
    assert not list(output.rglob("annotations.json"))
    assert not list(output.rglob("dataset.yaml"))


def test_stale_or_wrong_pothole_mix_evidence_is_rejected_atomically(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    review = json.loads(
        evidence["review_manifest"].read_text(encoding="utf-8")
    )
    review["audit"]["sha256"] = "0" * 64
    evidence["review_manifest"].write_text(
        json.dumps(review, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_review_archive(evidence["review_dir"], evidence["review_archive"])

    with pytest.raises(ValueError, match="audit report SHA-256"):
        record_stage_b_taxonomy_decision(
            splits_dir=evidence["splits"],
            rdd_decision_manifest_path=evidence["rdd_decision"],
            pothole_mix_audit_report_path=evidence["audit_report"],
            pothole_mix_review_manifest_path=evidence["review_manifest"],
            pothole_mix_review_archive_path=evidence["review_archive"],
            pothole_mix_review_archive_sha256=_sha256(
                evidence["review_archive"]
            ),
            output_dir=tmp_path / "taxonomy",
        )

    assert not (tmp_path / "taxonomy").exists()


def test_wrong_archive_hash_and_existing_output_are_rejected(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)

    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        record_stage_b_taxonomy_decision(
            splits_dir=evidence["splits"],
            rdd_decision_manifest_path=evidence["rdd_decision"],
            pothole_mix_audit_report_path=evidence["audit_report"],
            pothole_mix_review_manifest_path=evidence["review_manifest"],
            pothole_mix_review_archive_path=evidence["review_archive"],
            pothole_mix_review_archive_sha256="wrong",
            output_dir=tmp_path / "taxonomy",
        )

    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        record_stage_b_taxonomy_decision(
            splits_dir=evidence["splits"],
            rdd_decision_manifest_path=evidence["rdd_decision"],
            pothole_mix_audit_report_path=evidence["audit_report"],
            pothole_mix_review_manifest_path=evidence["review_manifest"],
            pothole_mix_review_archive_path=evidence["review_archive"],
            pothole_mix_review_archive_sha256=_sha256(
                evidence["review_archive"]
            ),
            output_dir=output,
        )


def test_cli_publishes_expected_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _write_evidence(tmp_path)
    output = tmp_path / "taxonomy"

    exit_code = main(
        [
            "--splits-dir",
            str(evidence["splits"]),
            "--rdd-decision-manifest",
            str(evidence["rdd_decision"]),
            "--pothole-mix-audit-report",
            str(evidence["audit_report"]),
            "--pothole-mix-review-manifest",
            str(evidence["review_manifest"]),
            "--pothole-mix-review-archive",
            str(evidence["review_archive"]),
            "--pothole-mix-review-archive-sha256",
            _sha256(evidence["review_archive"]),
            "--output-dir",
            str(output),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Stage-B three-class taxonomy decision recorded" in captured.out
    assert "changed to rejected: 2" in captured.out
    assert "Training dataset ready: NO" in captured.out
    assert (output / "taxonomy_decision_manifest.json").is_file()
    assert (output / "summary.md").is_file()


def _write_evidence(root: Path) -> dict[str, Path]:
    evidence_root = root / "evidence"
    evidence_root.mkdir()
    splits = evidence_root / "splits"
    split_path = splits / "train" / "annotations.json"
    split_path.parent.mkdir(parents=True)
    split_path.write_text('{"fixture": true}\n', encoding="utf-8")
    inputs = [
        {
            "split": "train",
            "path": "train/annotations.json",
            "sha256": _sha256(split_path),
            "images": 9,
            "annotations": 9,
        }
    ]
    decisions = [
        _decision(1, KAGGLE, "Pothole", "rejected"),
        _decision(2, KAGGLE, "Manhole", "rejected"),
        _decision(3, RDD, "Pothole", "rejected"),
        _decision(4, RDD, "Patch", "quarantined"),
        _decision(5, RDD, "Alligator Crack", "rejected"),
        _decision(6, POTHOLE_MIX, "Pothole", "quarantined"),
        _decision(7, POTHOLE_MIX, "Alligator Crack", "quarantined"),
        _decision(8, POTHOLE_MIX, "Longitudinal Crack", "quarantined"),
        _decision(9, POTHOLE_MIX, "Transverse Crack", "quarantined"),
    ]
    rdd_decision = {
        "schema_version": "1.0",
        "mode": "read_only_rdd_source_class_decision",
        "inputs": inputs,
        "summary": {
            "annotations_total": 9,
            "changed_to_rejected": 1,
            "quarantined": 5,
            "rdd_decision_gate_passed": True,
            "rejected": 4,
            "retained": 0,
            "training_dataset_ready": False,
        },
        "decisions": decisions,
        "read_only": _read_only(),
    }
    rdd_path = evidence_root / "rdd_decision_manifest.json"
    _write_json(rdd_path, rdd_decision)

    audit = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_selected_zip_audit",
        "archive": {"sha256": "a" * 64},
        "pairing": {
            "alias_pairs": 36,
            "exact_pairs": 980,
            "pairs": 1016,
            "pairing_gate_passed": True,
        },
        "classes": [
            _audit_class("Alligator Crack", 36),
            _audit_class("Longitudinal Crack", 50),
            _audit_class("Pothole", 625),
            _audit_class("Transverse Crack", 305),
        ],
        "totals": {
            "mask_integrity_gate_passed": True,
            "pairs": 1016,
            "training_dataset_ready": False,
        },
        "read_only": _read_only(),
    }
    review_dir = evidence_root / "pothole_mix_review"
    review_dir.mkdir()
    audit_path = review_dir / "audit_report.json"
    _write_json(audit_path, audit)
    samples = []
    for index, class_name in enumerate(
        (*FINAL_CLASSES, "Pothole"),
        start=1,
    ):
        preview = review_dir / f"{index}.png"
        preview.write_bytes(f"preview-{index}".encode())
        samples.append(
            {
                "canonical_class": class_name,
                "preview": preview.name,
                "preview_sha256": _sha256(preview),
            }
        )
    review = {
        "schema_version": "1.0",
        "mode": "pothole_mix_selected_zip_review_gallery",
        "audit": {
            "path": "audit_report.json",
            "sha256": _sha256(audit_path),
        },
        "samples": samples,
        "summary": {
            "classes": 4,
            "previews": 4,
            "training_dataset_ready": False,
        },
    }
    review_path = review_dir / "manifest.json"
    _write_json(review_path, review)
    (review_dir / "summary.md").write_text("review\n", encoding="utf-8")
    archive_path = evidence_root / "pothole_mix_review.tar.gz"
    _write_review_archive(review_dir, archive_path)
    return {
        "root": evidence_root,
        "splits": splits,
        "rdd_decision": rdd_path,
        "audit_report": audit_path,
        "review_manifest": review_path,
        "review_archive": archive_path,
        "review_dir": review_dir,
    }


def _decision(
    annotation_id: int,
    source: str,
    category: str,
    disposition: str,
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
        "reasons": [f"existing_{disposition}_reason"],
        "geometry_flags": [],
        "image_flags": [],
        "evidence_flags": [],
    }


def _audit_class(name: str, pairs: int) -> dict:
    return {
        "canonical_class": name,
        "pairs": pairs,
        "alias_pairs": 36 if name == "Pothole" else 0,
    }


def _read_only() -> dict[str, int]:
    return {
        "annotations_deleted": 0,
        "annotations_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_deleted": 0,
        "images_moved": 0,
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_review_archive(review_dir: Path, archive_path: Path) -> None:
    if archive_path.exists():
        archive_path.unlink()
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(review_dir, arcname="pothole_mix_selected_audit_v1")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
