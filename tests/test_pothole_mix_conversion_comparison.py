"""Tests for read-only Pothole-Mix crack conversion comparison."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import cv2  # type: ignore[reportMissingImports]
import numpy as np
import pytest  # type: ignore[reportMissingImports]

from scripts.compare_pothole_mix_crack_conversion import main
from src.data.pothole_mix_conversion_comparison import (
    compare_pothole_mix_crack_conversion,
)
from src.data.pothole_mix_source_audit import (
    audit_pothole_mix_selected_archive,
)


ARCHIVE_ROOT = "content/drive/MyDrive/RoadDamageCV/data/raw/pothole_mix"
FINAL_CLASSES = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)


def test_comparison_processes_only_frozen_crack_classes_and_is_read_only(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    archive_before = _sha256(evidence["archive"])
    audit_before = _tree_hashes(evidence["audit_dir"])
    taxonomy_before = _sha256(evidence["taxonomy"])

    result = compare_pothole_mix_crack_conversion(
        archive_path=evidence["archive"],
        expected_sha256=archive_before,
        audit_report_path=evidence["audit_report"],
        taxonomy_decision_manifest_path=evidence["taxonomy"],
        output_dir=tmp_path / "comparison",
        samples_per_class=2,
    )

    assert _sha256(evidence["archive"]) == archive_before
    assert _tree_hashes(evidence["audit_dir"]) == audit_before
    assert _sha256(evidence["taxonomy"]) == taxonomy_before
    report = result["report"]
    manifest = result["manifest"]
    assert report["schema_version"] == "1.0"
    assert report["mode"] == ("read_only_pothole_mix_crack_conversion_comparison")
    assert report["taxonomy"]["class_order"] == list(FINAL_CLASSES)
    assert report["summary"] == {
        "comparison_completed": True,
        "excluded_pothole_pairs": 2,
        "instance_definition_frozen": False,
        "pairs": 6,
        "training_dataset_ready": False,
    }
    assert {item["canonical_class"] for item in report["pairs"]} == set(FINAL_CLASSES)
    assert [item["canonical_class"] for item in report["classes"]] == list(
        FINAL_CLASSES
    )
    assert {item["canonical_class"]: item["pairs"] for item in report["classes"]} == {
        "Alligator Crack": 2,
        "Longitudinal Crack": 2,
        "Transverse Crack": 2,
    }
    merged = [
        item
        for item in report["pairs"]
        if item["canonical_class"] == "Alligator Crack"
        and item["canonical_stem"] == "a1"
    ][0]
    assert merged["raw"]["components_8_connected"] == 2
    assert merged["without_dilation"]["instances"] == 2
    assert merged["current_conversion"]["instances"] == 1
    assert merged["comparison"]["instance_delta_from_dilation"] == -1
    assert merged["comparison"]["dilation_added_pixels"] > 0
    assert merged["current_conversion"]["area_ratio_to_raw"] > 1.0
    assert all(
        0.0 <= item["current_conversion"]["iou_with_raw"] <= 1.0
        for item in report["pairs"]
    )
    assert report["read_only"] == {
        "archive_members_extracted": 0,
        "archive_members_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_modified": 0,
        "masks_modified": 0,
    }
    assert manifest["summary"] == {
        "classes": 3,
        "previews": 6,
        "training_dataset_ready": False,
    }
    assert len(manifest["samples"]) == 6
    assert {item["canonical_class"] for item in manifest["samples"]} == set(
        FINAL_CLASSES
    )
    output = tmp_path / "comparison"
    assert (output / "comparison_report.json").is_file()
    assert (output / "manifest.json").is_file()
    assert (output / "summary.md").is_file()
    assert len(list((output / "galleries").rglob("*.png"))) == 6
    assert not list(output.rglob("annotations.json"))
    assert not list(output.rglob("dataset.yaml"))


def test_stale_taxonomy_or_wrong_archive_hash_is_rejected_atomically(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    taxonomy = json.loads(evidence["taxonomy"].read_text(encoding="utf-8"))
    taxonomy["upstream_evidence"]["pothole_mix_audit_report"]["sha256"] = "0" * 64
    _write_json(evidence["taxonomy"], taxonomy)

    with pytest.raises(ValueError, match="audit report SHA-256"):
        compare_pothole_mix_crack_conversion(
            archive_path=evidence["archive"],
            expected_sha256=_sha256(evidence["archive"]),
            audit_report_path=evidence["audit_report"],
            taxonomy_decision_manifest_path=evidence["taxonomy"],
            output_dir=tmp_path / "comparison",
        )
    assert not (tmp_path / "comparison").exists()

    with pytest.raises(ValueError, match="Archive SHA-256 differs"):
        compare_pothole_mix_crack_conversion(
            archive_path=evidence["archive"],
            expected_sha256="0" * 64,
            audit_report_path=evidence["audit_report"],
            taxonomy_decision_manifest_path=evidence["taxonomy"],
            output_dir=tmp_path / "comparison",
        )


def test_non_crack_taxonomy_and_existing_output_are_rejected(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    taxonomy = json.loads(evidence["taxonomy"].read_text(encoding="utf-8"))
    taxonomy["final_taxonomy"]["class_order"].append("Pothole")
    _write_json(evidence["taxonomy"], taxonomy)

    with pytest.raises(ValueError, match="exact three-class crack order"):
        compare_pothole_mix_crack_conversion(
            archive_path=evidence["archive"],
            expected_sha256=_sha256(evidence["archive"]),
            audit_report_path=evidence["audit_report"],
            taxonomy_decision_manifest_path=evidence["taxonomy"],
            output_dir=tmp_path / "comparison",
        )

    evidence = _write_evidence(tmp_path / "second")
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        compare_pothole_mix_crack_conversion(
            archive_path=evidence["archive"],
            expected_sha256=_sha256(evidence["archive"]),
            audit_report_path=evidence["audit_report"],
            taxonomy_decision_manifest_path=evidence["taxonomy"],
            output_dir=output,
        )


def test_cli_publishes_expected_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _write_evidence(tmp_path)
    output = tmp_path / "comparison"

    exit_code = main(
        [
            "--archive",
            str(evidence["archive"]),
            "--archive-sha256",
            _sha256(evidence["archive"]),
            "--audit-report",
            str(evidence["audit_report"]),
            "--taxonomy-decision-manifest",
            str(evidence["taxonomy"]),
            "--output-dir",
            str(output),
            "--samples-per-class",
            "1",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Pothole-Mix crack conversion comparison completed" in captured.out
    assert "pairs: 6" in captured.out
    assert "Pothole pairs excluded: 2" in captured.out
    assert "Training dataset ready: NO" in captured.out
    assert (output / "comparison_report.json").is_file()
    assert (output / "manifest.json").is_file()


def _write_evidence(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "selected.zip"
    _write_archive(archive_path)
    audit_dir = root / "audit"
    audit_pothole_mix_selected_archive(
        archive_path=archive_path,
        expected_sha256=_sha256(archive_path),
        output_dir=audit_dir,
        samples_per_class=1,
    )
    audit_path = audit_dir / "audit_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    counts = {item["canonical_class"]: item["pairs"] for item in audit["classes"]}
    taxonomy = {
        "schema_version": "1.0",
        "mode": "read_only_stage_b_taxonomy_decision",
        "upstream_evidence": {
            "pothole_mix_audit_report": {
                "path": str(audit_path),
                "sha256": _sha256(audit_path),
            }
        },
        "final_taxonomy": {
            "class_order": list(FINAL_CLASSES),
            "class_ids": {
                class_name: class_id
                for class_id, class_name in enumerate(FINAL_CLASSES)
            },
            "removed_classes": ["Pothole", "Manhole", "Patch"],
            "scope_frozen": True,
        },
        "pothole_mix_scope": {
            "selected_pairs_by_class": counts,
            "excluded_selected_pothole_pairs": counts["Pothole"],
            "remaining_selected_crack_pairs": sum(
                counts[class_name] for class_name in FINAL_CLASSES
            ),
            "source_files_deleted": 0,
        },
        "summary": {
            "r4_exit_gate_passed": False,
            "taxonomy_scope_frozen": True,
            "training_dataset_ready": False,
        },
        "read_only": {
            "annotations_deleted": 0,
            "annotations_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_deleted": 0,
            "images_moved": 0,
        },
    }
    taxonomy_path = root / "taxonomy_decision_manifest.json"
    _write_json(taxonomy_path, taxonomy)
    return {
        "archive": archive_path,
        "audit_dir": audit_dir,
        "audit_report": audit_path,
        "taxonomy": taxonomy_path,
    }


def _write_archive(path: Path) -> None:
    masks = {
        "Aligator crack": (
            _mask([(10, 20, 10, 10), (24, 20, 10, 10)]),
            _mask([(20, 30, 14, 14)]),
        ),
        "Longitudinal crack": (
            _mask([(45, 8, 5, 40)]),
            _mask([(55, 15, 6, 35)]),
        ),
        "Potholes": (
            _mask([(20, 20, 20, 16)]),
            _mask([(50, 30, 18, 18)]),
        ),
        "Transverse crack": (
            _mask([(10, 35, 55, 5)]),
            _mask([(18, 50, 60, 6)]),
        ),
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for source_class, class_masks in masks.items():
            prefix = {
                "Aligator crack": "a",
                "Longitudinal crack": "l",
                "Potholes": "p",
                "Transverse crack": "t",
            }[source_class]
            for index, mask in enumerate(class_masks, start=1):
                _write_pair(
                    archive,
                    source_class=source_class,
                    stem=f"{prefix}{index}",
                    mask=mask,
                )


def _write_pair(
    archive: zipfile.ZipFile,
    *,
    source_class: str,
    stem: str,
    mask: np.ndarray,
) -> None:
    image = np.full((80, 100, 3), 110, dtype=np.uint8)
    image[mask[:, :, 0] > 0] = (55, 55, 55)
    base = f"{ARCHIVE_ROOT}/{source_class}"
    archive.writestr(f"{base}/Images/{stem}.png", _encode(image))
    archive.writestr(f"{base}/Masks/{stem}.png", _encode(mask))


def _mask(blobs: list[tuple[int, int, int, int]]) -> np.ndarray:
    pixels = np.zeros((80, 100, 3), dtype=np.uint8)
    for x, y, width, height in blobs:
        pixels[y : y + height, x : x + width] = (255, 255, 255)
    return pixels


def _encode(pixels: np.ndarray) -> bytes:
    encoded, buffer = cv2.imencode(".png", pixels)
    assert encoded
    return buffer.tobytes()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
