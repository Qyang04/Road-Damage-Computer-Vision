"""Tests for the read-only Pothole-Mix split-feasibility audit."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest  # type: ignore[reportMissingImports]
from PIL import Image

from scripts.audit_pothole_mix_candidate_splits import main
from src.data import pothole_mix_split_artifacts
from src.data.pothole_mix_split_audit import (
    audit_pothole_mix_candidate_splits,
)


CLASSES = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)


def test_audit_flags_original_support_gap_and_near_duplicate_frames(
    tmp_path: Path,
) -> None:
    evidence = _write_fixture(tmp_path)
    output = tmp_path / "split-audit"

    report = _run_audit(evidence, output)

    assert report["summary"] == {
        "candidate_images": 8,
        "cross_split_exact_duplicate_groups": 0,
        "cross_split_near_duplicate_pairs": 1,
        "exact_duplicate_image_groups": 0,
        "near_duplicate_clusters": 1,
        "near_duplicate_pairs": 1,
        "original_split_reuse_ready": False,
        "original_split_support_gate_passed": False,
        "scene_family_groups_frozen": False,
        "split_construction_ready": False,
        "training_dataset_ready": False,
        "zero_support_cells": 1,
    }
    assert report["support"]["by_class_and_original_split"] == {
        "Alligator Crack": {
            "testing": 1,
            "training": 1,
            "validation": 0,
        },
        "Longitudinal Crack": {
            "testing": 1,
            "training": 1,
            "validation": 1,
        },
        "Transverse Crack": {
            "testing": 1,
            "training": 1,
            "validation": 1,
        },
    }
    pair = report["near_duplicate_pairs"][0]
    assert pair["hamming_distance"] == 0
    assert {
        pair["left"]["canonical_stem"],
        pair["right"]["canonical_stem"],
    } == {"alligator-train", "alligator-test"}
    assert pair["crosses_original_split"] is True
    assert report["algorithm"]["perceptual_hash"] == "phash-8x8"
    assert report["algorithm"]["hamming_threshold"] == 5
    assert report["algorithm"]["automatic_duplicate_decisions"] is False
    assert report["read_only"]["dataset_outputs_written"] == 0
    assert (output / "split_audit_report.json").is_file()
    assert (output / "summary.md").is_file()
    assert (output / "manifest.json").is_file()
    previews = list((output / "previews").glob("*.png"))
    assert len(previews) == 1


def test_complete_class_support_does_not_claim_original_split_is_reusable(
    tmp_path: Path,
) -> None:
    evidence = _write_fixture(tmp_path, alligator_validation=True)

    report = _run_audit(evidence, tmp_path / "split-audit")

    assert report["summary"]["zero_support_cells"] == 0
    assert report["summary"]["original_split_support_gate_passed"] is True
    assert report["summary"]["cross_split_near_duplicate_pairs"] == 1
    assert report["summary"]["scene_family_groups_frozen"] is False
    assert report["summary"]["original_split_reuse_ready"] is False


def test_audit_is_deterministic_and_binds_exact_input_hashes(
    tmp_path: Path,
) -> None:
    evidence = _write_fixture(tmp_path)

    first = _run_audit(evidence, tmp_path / "first")
    second = _run_audit(evidence, tmp_path / "second")

    first_without_paths = _without_runtime_paths(first)
    second_without_paths = _without_runtime_paths(second)
    assert first_without_paths == second_without_paths

    with pytest.raises(ValueError, match="Provenance report SHA-256 differs"):
        audit_pothole_mix_candidate_splits(
            selected_archive_path=evidence["archive"],
            selected_archive_sha256=_sha256(evidence["archive"]),
            provenance_report_path=evidence["report"],
            provenance_report_sha256="0" * 64,
            output_dir=tmp_path / "wrong-hash",
        )
    assert not (tmp_path / "wrong-hash").exists()


def test_audit_rejects_unsafe_members_and_existing_output(
    tmp_path: Path,
) -> None:
    evidence = _write_fixture(tmp_path)
    report = json.loads(evidence["report"].read_text(encoding="utf-8"))
    report["candidates"][0]["selected"]["image_member"] = "../escape.png"
    _write_json(evidence["report"], report)

    with pytest.raises(ValueError, match="unsafe selected image member"):
        _run_audit(evidence, tmp_path / "unsafe")
    assert not (tmp_path / "unsafe").exists()

    evidence = _write_fixture(tmp_path / "second")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        _run_audit(evidence, existing)


@pytest.mark.parametrize(
    ("archive_risk", "expected_message"),
    (
        ("encrypted", "encrypted file"),
        ("symlink", "symbolic link"),
        ("casefold_collision", "duplicate path"),
    ),
)
def test_audit_rejects_unsafe_archive_metadata(
    tmp_path: Path,
    archive_risk: str,
    expected_message: str,
) -> None:
    evidence = _write_fixture(tmp_path)

    if archive_risk == "encrypted":
        _mark_zip_members_encrypted(evidence["archive"])
    elif archive_risk == "symlink":
        link = zipfile.ZipInfo("selected/link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(evidence["archive"], "a") as archive:
            archive.writestr(link, "target")
    else:
        provenance = json.loads(
            evidence["report"].read_text(encoding="utf-8")
        )
        existing = provenance["candidates"][0]["selected"]["image_member"]
        with zipfile.ZipFile(evidence["archive"], "a") as archive:
            archive.writestr(existing.upper(), b"collision")
    _refresh_archive_identity(evidence)

    with pytest.raises(ValueError, match=expected_message):
        _run_audit(evidence, tmp_path / "unsafe-archive")

    assert not (tmp_path / "unsafe-archive").exists()


def test_evidence_changed_while_rendering_is_not_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = _write_fixture(tmp_path)
    output = tmp_path / "split-audit"
    original_render = pothole_mix_split_artifacts._render_previews

    def mutate_report_then_render(*args, **kwargs):
        report = json.loads(evidence["report"].read_text(encoding="utf-8"))
        report["concurrent_change"] = True
        _write_json(evidence["report"], report)
        return original_render(*args, **kwargs)

    monkeypatch.setattr(
        pothole_mix_split_artifacts,
        "_render_previews",
        mutate_report_then_render,
    )

    with pytest.raises(ValueError, match="provenance report changed during"):
        _run_audit(evidence, output)

    assert not output.exists()


def test_archive_changed_while_rendering_is_not_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = _write_fixture(tmp_path)
    output = tmp_path / "split-audit"
    original_render = pothole_mix_split_artifacts._render_previews

    def render_then_mutate_archive(*args, **kwargs):
        result = original_render(*args, **kwargs)
        with evidence["archive"].open("ab") as handle:
            handle.write(b"concurrent archive drift")
        return result

    monkeypatch.setattr(
        pothole_mix_split_artifacts,
        "_render_previews",
        render_then_mutate_archive,
    )

    with pytest.raises(ValueError, match="selected archive changed during"):
        _run_audit(evidence, output)

    assert not output.exists()


def test_cli_publishes_read_only_split_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _write_fixture(tmp_path)
    output = tmp_path / "split-audit"

    exit_code = main(
        [
            "--selected-archive",
            str(evidence["archive"]),
            "--selected-archive-sha256",
            _sha256(evidence["archive"]),
            "--provenance-report",
            str(evidence["report"]),
            "--provenance-report-sha256",
            _sha256(evidence["report"]),
            "--output-dir",
            str(output),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Pothole-Mix split-feasibility audit completed" in captured.out
    assert "Original split reusable: NO" in captured.out
    assert "Training dataset ready: NO" in captured.out


def _run_audit(evidence: dict[str, Path], output: Path) -> dict:
    return audit_pothole_mix_candidate_splits(
        selected_archive_path=evidence["archive"],
        selected_archive_sha256=_sha256(evidence["archive"]),
        provenance_report_path=evidence["report"],
        provenance_report_sha256=_sha256(evidence["report"]),
        output_dir=output,
    )


def _write_fixture(
    root: Path,
    *,
    alligator_validation: bool = False,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "selected.zip"
    base = _pattern(3)
    records = [
        ("Alligator Crack", "alligator-train", "training", base, 0),
        ("Alligator Crack", "alligator-test", "testing", base, 9),
        ("Longitudinal Crack", "long-train", "training", _pattern(11), 6),
        ("Longitudinal Crack", "long-val", "validation", _pattern(19), 6),
        ("Longitudinal Crack", "long-test", "testing", _pattern(29), 6),
        ("Transverse Crack", "trans-train", "training", _pattern(37), 6),
        ("Transverse Crack", "trans-val", "validation", _pattern(43), 6),
        ("Transverse Crack", "trans-test", "testing", _pattern(53), 6),
    ]
    if alligator_validation:
        records.append(
            (
                "Alligator Crack",
                "alligator-val",
                "validation",
                _pattern(61),
                6,
            )
        )
    candidates = []
    with zipfile.ZipFile(archive_path, "w") as archive:
        for index, (
            class_name,
            stem,
            original_split,
            pixels,
            compress_level,
        ) in enumerate(records):
            payload = _png_bytes(pixels, compress_level=compress_level)
            image_member = f"selected/{class_name}/Images/{stem}.png"
            archive.writestr(image_member, payload)
            candidates.append(
                {
                    "canonical_class": class_name,
                    "canonical_stem": stem,
                    "selected": {
                        "image_member": image_member,
                        "image_sha256": _sha256_bytes(payload),
                        "mask_member": (
                            f"selected/{class_name}/Masks/{stem}.png"
                        ),
                        "mask_sha256": f"{index + 1:064x}",
                        "pairing": "exact",
                    },
                    "status": "resolved",
                    "original": {
                        "image_member": (
                            "pothole-mix/"
                            f"{original_split}/source/images/{stem}.png"
                        ),
                        "image_stem": stem,
                        "mask_member": (
                            "pothole-mix/"
                            f"{original_split}/source/masks/{stem}.png"
                        ),
                        "mask_stem": stem,
                        "split": original_split,
                        "subdataset": "source",
                    },
                }
            )
    report_path = root / "provenance_report.json"
    provenance = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_candidate_provenance_reconstruction",
        "archives": {
            "selected": {
                "bytes": archive_path.stat().st_size,
                "path": str(archive_path),
                "sha256": _sha256(archive_path),
            }
        },
        "algorithm": {
            "filename_only_matches_accepted": False,
            "match_key": (
                "sha256_exact_image_bytes_plus_sha256_exact_mask_bytes"
            ),
            "perceptual_hash_enabled": False,
        },
        "taxonomy": {
            "class_ids": {
                class_name: index
                for index, class_name in enumerate(CLASSES)
            },
            "class_order": list(CLASSES),
        },
        "summary": {
            "candidate_ambiguous": 0,
            "candidate_pairs": len(candidates),
            "candidate_resolved": len(candidates),
            "candidate_unresolved": 0,
            "provenance_gate_passed": True,
            "training_dataset_ready": False,
        },
        "candidates": candidates,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
        },
    }
    _write_json(report_path, provenance)
    return {"archive": archive_path, "report": report_path}


def _pattern(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    pixels[:, ::8] = 255 - pixels[:, ::8]
    return pixels


def _png_bytes(pixels: np.ndarray, *, compress_level: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(
        buffer,
        format="PNG",
        compress_level=compress_level,
    )
    return buffer.getvalue()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _refresh_archive_identity(evidence: dict[str, Path]) -> None:
    provenance = json.loads(evidence["report"].read_text(encoding="utf-8"))
    provenance["archives"]["selected"].update(
        {
            "bytes": evidence["archive"].stat().st_size,
            "sha256": _sha256(evidence["archive"]),
        }
    )
    _write_json(evidence["report"], provenance)


def _mark_zip_members_encrypted(path: Path) -> None:
    payload = bytearray(path.read_bytes())
    signatures = (
        (b"PK\x03\x04", 6),
        (b"PK\x01\x02", 8),
    )
    for signature, flag_offset in signatures:
        cursor = 0
        while True:
            cursor = payload.find(signature, cursor)
            if cursor < 0:
                break
            field = cursor + flag_offset
            flags = int.from_bytes(payload[field : field + 2], "little")
            payload[field : field + 2] = (flags | 0x1).to_bytes(2, "little")
            cursor = field + 2
    path.write_bytes(payload)


def _without_runtime_paths(report: dict) -> dict:
    copied = json.loads(json.dumps(report))
    copied["inputs"]["selected_archive"]["path"] = "<archive>"
    copied["inputs"]["provenance_report"]["path"] = "<report>"
    return copied
