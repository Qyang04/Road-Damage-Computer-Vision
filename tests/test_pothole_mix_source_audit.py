"""Tests for the read-only Pothole-Mix selected-source ZIP audit."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import cv2  # type: ignore[reportMissingImports]
import numpy as np
import pytest  # type: ignore[reportMissingImports]

from scripts.audit_pothole_mix_selected_archive import main
from src.data.pothole_mix_source_audit import audit_pothole_mix_selected_archive


ARCHIVE_ROOT = "content/drive/MyDrive/RoadDamageCV/data/raw/pothole_mix"
CLASS_MAP = {
    "Aligator crack": "Alligator Crack",
    "Longitudinal crack": "Longitudinal Crack",
    "Potholes": "Pothole",
    "Transverse crack": "Transverse Crack",
}


def test_zip_audit_is_deterministic_complete_and_read_only(tmp_path: Path) -> None:
    archive_path = _write_valid_archive(tmp_path / "selected.zip")
    archive_before = _sha256(archive_path)

    first = audit_pothole_mix_selected_archive(
        archive_path=archive_path,
        expected_sha256=archive_before,
        output_dir=tmp_path / "audit_a",
        samples_per_class=2,
        seed=42,
    )
    second = audit_pothole_mix_selected_archive(
        archive_path=archive_path,
        expected_sha256=archive_before,
        output_dir=tmp_path / "audit_b",
        samples_per_class=2,
        seed=42,
    )

    assert _sha256(archive_path) == archive_before
    assert first["report"] == second["report"]
    assert first["manifest"] == second["manifest"]

    report = first["report"]
    assert report["schema_version"] == "1.0"
    assert report["mode"] == "read_only_pothole_mix_selected_zip_audit"
    assert report["class_folder_map"] == CLASS_MAP
    assert report["pairing"] == {
        "alias_pairs": 1,
        "alias_rule": {
            "folder": "Potholes",
            "image_suffix_regex": r" \(2\) \(1\)$",
            "scope": "unpaired image stems only",
        },
        "exact_pairs": 7,
        "images": 8,
        "masks": 8,
        "pairing_gate_passed": True,
        "pairs": 8,
        "unexpected_files": 0,
    }
    assert report["totals"]["pairs"] == 8
    assert report["totals"]["dimension_mismatches"] == 1
    assert report["totals"]["empty_by_background_inference"] == 1
    assert report["totals"]["single_colour_masks"] == 1
    assert report["totals"]["mask_integrity_gate_passed"] is False
    assert report["totals"]["training_dataset_ready"] is False
    assert {item["canonical_class"] for item in report["classes"]} == set(
        CLASS_MAP.values()
    )
    assert {
        item["canonical_class"]: item["pairs"] for item in report["classes"]
    } == {
        "Alligator Crack": 2,
        "Longitudinal Crack": 2,
        "Pothole": 2,
        "Transverse Crack": 2,
    }

    alias_pair = next(item for item in report["pairs"] if item["pairing"] == "alias")
    assert alias_pair["source_class_folder"] == "Potholes"
    assert alias_pair["image_stem"] == "0013 (2) (1)"
    assert alias_pair["mask_stem"] == "0013"
    assert alias_pair["canonical_stem"] == "0013"
    assert alias_pair["flags"] == ["filename_alias"]

    mismatched = next(
        item for item in report["pairs"] if "dimension_mismatch" in item["flags"]
    )
    assert mismatched["image"]["shape"] == [24, 32, 3]
    assert mismatched["mask"]["shape"] == [12, 16, 3]
    assert mismatched["mask"]["foreground"]["components_8_connected"] == 1

    blank = next(
        item
        for item in report["pairs"]
        if "empty_by_background_inference" in item["flags"]
    )
    assert blank["mask"]["unique_colour_count"] == 1
    assert blank["mask"]["foreground"]["pixels"] == 0

    manifest = first["manifest"]
    assert manifest["schema_version"] == "1.0"
    assert manifest["mode"] == "pothole_mix_selected_zip_review_gallery"
    assert manifest["summary"] == {
        "classes": 4,
        "previews": 8,
        "training_dataset_ready": False,
        "unavailable": 0,
    }
    assert manifest["selection"] == {
        "diagnostic_only": True,
        "samples_per_class": 2,
        "seed": 42,
        "strategy": "diagnostic-priority-then-deterministic-fill",
    }
    for sample in manifest["samples"]:
        preview_a = tmp_path / "audit_a" / sample["preview"]
        preview_b = tmp_path / "audit_b" / sample["preview"]
        assert preview_a.is_file()
        assert preview_a.read_bytes() == preview_b.read_bytes()
        assert _sha256(preview_a) == sample["preview_sha256"]

    assert (tmp_path / "audit_a" / "audit_report.json").is_file()
    assert (tmp_path / "audit_a" / "manifest.json").is_file()
    summary = (tmp_path / "audit_a" / "summary.md").read_text(encoding="utf-8")
    assert "No archive member was extracted" in summary
    assert "Instance-definition decision: PENDING" in summary
    assert not list((tmp_path / "audit_a").rglob("Images"))
    assert not list((tmp_path / "audit_a").rglob("Masks"))


def test_wrong_sha_rejects_without_output(tmp_path: Path) -> None:
    archive_path = _write_valid_archive(tmp_path / "selected.zip")

    with pytest.raises(ValueError, match="SHA-256 differs"):
        audit_pothole_mix_selected_archive(
            archive_path=archive_path,
            expected_sha256="0" * 64,
            output_dir=tmp_path / "audit",
        )

    assert not (tmp_path / "audit").exists()


def test_unsafe_archive_member_rejects_without_output(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.png", b"unsafe")

    with pytest.raises(ValueError, match="unsafe path"):
        audit_pothole_mix_selected_archive(
            archive_path=archive_path,
            expected_sha256=_sha256(archive_path),
            output_dir=tmp_path / "audit",
        )

    assert not (tmp_path / "audit").exists()


def test_incomplete_pairing_rejects_without_output(tmp_path: Path) -> None:
    archive_path = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for source_class in CLASS_MAP:
            _write_pair(
                archive,
                source_class=source_class,
                image_name="only-image.png",
                mask_name=(
                    None if source_class == "Potholes" else "only-image.png"
                ),
            )

    with pytest.raises(ValueError, match="incomplete or ambiguous"):
        audit_pothole_mix_selected_archive(
            archive_path=archive_path,
            expected_sha256=_sha256(archive_path),
            output_dir=tmp_path / "audit",
        )

    assert not (tmp_path / "audit").exists()


def test_existing_output_and_invalid_sample_count_are_rejected(
    tmp_path: Path,
) -> None:
    archive_path = _write_valid_archive(tmp_path / "selected.zip")
    output_dir = tmp_path / "existing"
    output_dir.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        audit_pothole_mix_selected_archive(
            archive_path=archive_path,
            expected_sha256=_sha256(archive_path),
            output_dir=output_dir,
        )

    with pytest.raises(ValueError, match="samples_per_class must be positive"):
        audit_pothole_mix_selected_archive(
            archive_path=archive_path,
            expected_sha256=_sha256(archive_path),
            output_dir=tmp_path / "audit",
            samples_per_class=0,
        )


def test_cli_publishes_expected_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    archive_path = _write_valid_archive(tmp_path / "selected.zip")
    output_dir = tmp_path / "audit"

    exit_code = main(
        [
            "--archive",
            str(archive_path),
            "--archive-sha256",
            _sha256(archive_path),
            "--output-dir",
            str(output_dir),
            "--samples-per-class",
            "1",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Pothole-Mix selected ZIP read-only audit completed" in captured.out
    assert "pairs: 8" in captured.out
    assert "alias pairs: 1" in captured.out
    assert "Training dataset ready: NO" in captured.out
    assert (output_dir / "audit_report.json").is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "summary.md").is_file()


def _write_valid_archive(path: Path) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for source_class, prefix in (
            ("Aligator crack", "a"),
            ("Longitudinal crack", "l"),
            ("Potholes", "p"),
            ("Transverse crack", "t"),
        ):
            first_mask = _mask(24, 32, [(2, 2, 6, 6), (20, 12, 5, 5)])
            second_mask = _mask(24, 32, [(8, 5, 10, 8)])
            first_name = f"{prefix}1.png"
            first_mask_name = first_name
            if source_class == "Potholes":
                first_name = "0013 (2) (1).png"
                first_mask_name = "0013.png"
            _write_pair(
                archive,
                source_class=source_class,
                image_name=first_name,
                mask_name=first_mask_name,
                mask=first_mask,
            )
            if source_class == "Aligator crack":
                second_mask = np.zeros((24, 32, 3), dtype=np.uint8)
            if source_class == "Transverse crack":
                second_mask = _mask(12, 16, [(2, 2, 6, 5)])
            _write_pair(
                archive,
                source_class=source_class,
                image_name=f"{prefix}2.png",
                mask_name=f"{prefix}2.png",
                mask=second_mask,
            )
    return path


def _write_pair(
    archive: zipfile.ZipFile,
    *,
    source_class: str,
    image_name: str,
    mask_name: str | None,
    mask: np.ndarray | None = None,
) -> None:
    image = np.full((24, 32, 3), 90, dtype=np.uint8)
    image_path = f"{ARCHIVE_ROOT}/{source_class}/Images/{image_name}"
    archive.writestr(image_path, _encode(".png", image))
    if mask_name is not None:
        mask_pixels = mask if mask is not None else _mask(24, 32, [(4, 4, 8, 8)])
        mask_path = f"{ARCHIVE_ROOT}/{source_class}/Masks/{mask_name}"
        archive.writestr(mask_path, _encode(".png", mask_pixels))


def _mask(
    height: int,
    width: int,
    blobs: list[tuple[int, int, int, int]],
) -> np.ndarray:
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    for x, y, blob_width, blob_height in blobs:
        pixels[y : y + blob_height, x : x + blob_width] = (255, 255, 255)
    return pixels


def _encode(suffix: str, pixels: np.ndarray) -> bytes:
    encoded, buffer = cv2.imencode(suffix, pixels)
    assert encoded
    return buffer.tobytes()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
