"""Tests for exact Pothole-Mix candidate provenance reconstruction."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]

from scripts.reconstruct_pothole_mix_candidate_provenance import main
from src.data.pothole_mix_provenance import (
    reconstruct_pothole_mix_candidate_provenance,
)


FINAL_CLASSES = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)


def test_exact_pair_hash_matching_is_read_only_and_conservative(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    selected_before = _sha256(evidence["selected_archive"])
    original_before = _sha256(evidence["original_archive"])
    reports_before = _tree_hashes(evidence["evidence_dir"])

    report = _reconstruct(evidence, tmp_path / "provenance")

    assert _sha256(evidence["selected_archive"]) == selected_before
    assert _sha256(evidence["original_archive"]) == original_before
    assert _tree_hashes(evidence["evidence_dir"]) == reports_before
    assert report["mode"] == (
        "read_only_pothole_mix_candidate_provenance_reconstruction"
    )
    assert report["algorithm"] == {
        "filename_only_matches_accepted": False,
        "match_key": "sha256_exact_image_bytes_plus_sha256_exact_mask_bytes",
        "perceptual_hash_enabled": False,
    }
    assert report["taxonomy"]["class_order"] == list(FINAL_CLASSES)
    assert report["summary"] == {
        "candidate_ambiguous": 1,
        "candidate_pairs": 4,
        "candidate_resolved": 2,
        "candidate_unresolved": 1,
        "capacity_quarantined_pairs": 0,
        "provenance_gate_passed": False,
        "selected_audit_pairs": 5,
        "taxonomy_excluded_pairs": 1,
        "training_dataset_ready": False,
    }
    assert report["original_index"]["complete_pairs"] == 7
    assert report["original_index"]["splits"] == [
        "testing",
        "training",
        "validation",
    ]
    assert report["original_index"]["subdatasets"] == [
        "cnr-road-dataset",
        "crack500",
        "cracks-and-potholes-in-road",
        "edmcrack600",
        "gaps384",
        "pothole600",
    ]
    records = {
        (item["canonical_class"], item["canonical_stem"]): item
        for item in report["candidates"]
    }
    assert records[("Alligator Crack", "a1")]["status"] == "resolved"
    assert records[("Alligator Crack", "a1")]["original"] == {
        "image_member": (
            "pothole-mix/training/crack500/images/original_a.png"
        ),
        "image_stem": "original_a",
        "mask_member": "pothole-mix/training/crack500/masks/original_a.png",
        "mask_stem": "original_a",
        "split": "training",
        "subdataset": "crack500",
    }
    assert records[("Longitudinal Crack", "l1")]["status"] == "resolved"
    ambiguous = records[("Transverse Crack", "t1")]
    assert ambiguous["status"] == "ambiguous"
    assert ambiguous["reason"] == "multiple_exact_original_image_mask_pairs"
    assert len(ambiguous["candidates"]) == 2
    unresolved = records[("Transverse Crack", "t2")]
    assert unresolved["status"] == "unresolved"
    assert unresolved["reason"] == (
        "exact_image_hash_without_matching_mask_hash"
    )
    assert report["coverage"]["resolved_by_split"] == {
        "training": 1,
        "validation": 1,
    }
    assert report["read_only"] == {
        "archive_members_extracted": 0,
        "archive_members_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_modified": 0,
        "masks_modified": 0,
    }
    output = tmp_path / "provenance"
    assert (output / "provenance_report.json").is_file()
    assert (output / "summary.md").is_file()
    assert not list(output.rglob("annotations.json"))


def test_image_only_match_is_not_accepted_as_provenance(tmp_path: Path) -> None:
    evidence = _write_evidence(tmp_path)
    report = _reconstruct(evidence, tmp_path / "provenance")

    unresolved = next(
        item
        for item in report["candidates"]
        if item["canonical_stem"] == "t2"
    )

    assert unresolved["status"] == "unresolved"
    assert unresolved["reason"] == (
        "exact_image_hash_without_matching_mask_hash"
    )
    assert "original_candidates" not in unresolved


def test_wrong_hash_and_unsafe_original_archive_are_rejected_atomically(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)

    with pytest.raises(ValueError, match="Original archive SHA-256 differs"):
        reconstruct_pothole_mix_candidate_provenance(
            selected_archive_path=evidence["selected_archive"],
            selected_archive_sha256=_sha256(evidence["selected_archive"]),
            original_archive_path=evidence["original_archive"],
            original_archive_sha256="0" * 64,
            selected_audit_report_path=evidence["audit"],
            comparison_report_path=evidence["comparison"],
            conversion_policy_manifest_path=evidence["policy"],
            conversion_policy_manifest_sha256=_sha256(evidence["policy"]),
            output_dir=tmp_path / "provenance",
        )
    assert not (tmp_path / "provenance").exists()

    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as archive:
        archive.writestr("../escape.png", b"unsafe")

    with pytest.raises(ValueError, match="unsafe path"):
        reconstruct_pothole_mix_candidate_provenance(
            selected_archive_path=evidence["selected_archive"],
            selected_archive_sha256=_sha256(evidence["selected_archive"]),
            original_archive_path=unsafe,
            original_archive_sha256=_sha256(unsafe),
            selected_audit_report_path=evidence["audit"],
            comparison_report_path=evidence["comparison"],
            conversion_policy_manifest_path=evidence["policy"],
            conversion_policy_manifest_sha256=_sha256(evidence["policy"]),
            output_dir=tmp_path / "unsafe-provenance",
        )
    assert not (tmp_path / "unsafe-provenance").exists()


def test_stale_evidence_chain_and_existing_output_are_rejected(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    policy = _read_json(evidence["policy"])
    policy["upstream_evidence"]["comparison_report"]["sha256"] = "0" * 64
    _write_json(evidence["policy"], policy)

    with pytest.raises(ValueError, match="comparison report SHA-256"):
        _reconstruct(evidence, tmp_path / "provenance")
    assert not (tmp_path / "provenance").exists()

    evidence = _write_evidence(tmp_path / "second")
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        _reconstruct(evidence, output)


def test_evidence_changed_during_reconstruction_is_rejected(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    output = tmp_path / "provenance"
    changed = False

    def mutate_audit_after_validation(_message: str) -> None:
        nonlocal changed
        if changed:
            return
        audit = _read_json(evidence["audit"])
        audit["concurrent_change"] = True
        _write_json(evidence["audit"], audit)
        changed = True

    with pytest.raises(
        ValueError,
        match="selected archive audit report changed during",
    ):
        reconstruct_pothole_mix_candidate_provenance(
            selected_archive_path=evidence["selected_archive"],
            selected_archive_sha256=_sha256(evidence["selected_archive"]),
            original_archive_path=evidence["original_archive"],
            original_archive_sha256=_sha256(evidence["original_archive"]),
            selected_audit_report_path=evidence["audit"],
            comparison_report_path=evidence["comparison"],
            conversion_policy_manifest_path=evidence["policy"],
            conversion_policy_manifest_sha256=_sha256(evidence["policy"]),
            output_dir=output,
            progress_callback=mutate_audit_after_validation,
        )

    assert changed is True
    assert not output.exists()


def test_cli_publishes_provenance_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _write_evidence(tmp_path)
    output = tmp_path / "provenance"

    exit_code = main(
        [
            "--selected-archive",
            str(evidence["selected_archive"]),
            "--selected-archive-sha256",
            _sha256(evidence["selected_archive"]),
            "--original-archive",
            str(evidence["original_archive"]),
            "--original-archive-sha256",
            _sha256(evidence["original_archive"]),
            "--selected-audit-report",
            str(evidence["audit"]),
            "--comparison-report",
            str(evidence["comparison"]),
            "--conversion-policy-manifest",
            str(evidence["policy"]),
            "--conversion-policy-manifest-sha256",
            _sha256(evidence["policy"]),
            "--output-dir",
            str(output),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Pothole-Mix candidate provenance reconstruction completed" in (
        captured.out
    )
    assert "resolved: 2/4" in captured.out
    assert "ambiguous: 1" in captured.out
    assert "unresolved: 1" in captured.out
    assert "Training dataset ready: NO" in captured.out


def _reconstruct(evidence: dict[str, Path], output: Path) -> dict:
    return reconstruct_pothole_mix_candidate_provenance(
        selected_archive_path=evidence["selected_archive"],
        selected_archive_sha256=_sha256(evidence["selected_archive"]),
        original_archive_path=evidence["original_archive"],
        original_archive_sha256=_sha256(evidence["original_archive"]),
        selected_audit_report_path=evidence["audit"],
        comparison_report_path=evidence["comparison"],
        conversion_policy_manifest_path=evidence["policy"],
        conversion_policy_manifest_sha256=_sha256(evidence["policy"]),
        output_dir=output,
    )


def _write_evidence(root: Path) -> dict[str, Path]:
    evidence_dir = root / "evidence"
    evidence_dir.mkdir(parents=True)
    selected_archive = root / "selected.zip"
    selected_pairs = {
        ("Alligator Crack", "a1"): (b"image-a", b"mask-a"),
        ("Longitudinal Crack", "l1"): (b"image-l", b"mask-l"),
        ("Transverse Crack", "t1"): (b"image-t", b"mask-t"),
        ("Transverse Crack", "t2"): (b"image-u", b"mask-u"),
        ("Pothole", "p1"): (b"image-p", b"mask-p"),
    }
    _write_selected_archive(selected_archive, selected_pairs)
    audit_path = evidence_dir / "audit_report.json"
    audit = _selected_audit(selected_archive, selected_pairs)
    _write_json(audit_path, audit)

    comparison_path = evidence_dir / "comparison_report.json"
    comparison = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_crack_conversion_comparison",
        "source_archive": {
            "path": str(selected_archive),
            "sha256": _sha256(selected_archive),
        },
        "upstream_evidence": {
            "pothole_mix_audit_report": {
                "path": str(audit_path),
                "sha256": _sha256(audit_path),
            }
        },
        "summary": {
            "comparison_completed": True,
            "excluded_pothole_pairs": 1,
            "pairs": 4,
            "training_dataset_ready": False,
        },
    }
    _write_json(comparison_path, comparison)

    policy_path = evidence_dir / "conversion_policy_decision_manifest.json"
    decisions = [
        {
            "canonical_class": class_name,
            "canonical_stem": stem,
            "image_member": _selected_member(class_name, "Images", stem),
            "mask_member": _selected_member(class_name, "Masks", stem),
            "disposition": "candidate",
            "reasons": [],
        }
        for class_name, stem in selected_pairs
        if class_name in FINAL_CLASSES
    ]
    policy = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_conversion_policy_decision",
        "upstream_evidence": {
            "comparison_report": {
                "path": str(comparison_path),
                "sha256": _sha256(comparison_path),
            }
        },
        "taxonomy": {
            "class_order": list(FINAL_CLASSES),
            "class_ids": {
                class_name: index
                for index, class_name in enumerate(FINAL_CLASSES)
            },
        },
        "summary": {
            "candidate_pairs": 4,
            "comparison_pairs": 4,
            "conversion_policy_frozen": True,
            "proxy_instance_definition_frozen": True,
            "quarantined_over_capacity": 0,
            "training_dataset_ready": False,
        },
        "conversion_policy": {
            "accepted": True,
            "current_merge_gap_px": 7,
            "instance_identity": "proxy_not_human_annotated",
        },
        "capacity_policy": {
            "query_capacity": 100,
        },
        "pair_decisions": decisions,
        "read_only": {
            "archive_members_extracted": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
            "split_files_modified": 0,
        },
    }
    _write_json(policy_path, policy)

    original_archive = root / "original.zip"
    _write_original_archive(original_archive, selected_pairs)
    return {
        "audit": audit_path,
        "comparison": comparison_path,
        "evidence_dir": evidence_dir,
        "original_archive": original_archive,
        "policy": policy_path,
        "selected_archive": selected_archive,
    }


def _write_selected_archive(
    path: Path,
    pairs: dict[tuple[str, str], tuple[bytes, bytes]],
) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for (class_name, stem), (image, mask) in pairs.items():
            archive.writestr(_selected_member(class_name, "Images", stem), image)
            archive.writestr(_selected_member(class_name, "Masks", stem), mask)


def _selected_audit(
    archive: Path,
    pairs: dict[tuple[str, str], tuple[bytes, bytes]],
) -> dict:
    records = []
    for (class_name, stem), (image, mask) in pairs.items():
        records.append(
            {
                "source_class_folder": class_name,
                "canonical_class": class_name,
                "canonical_stem": stem,
                "pairing": "exact",
                "image_member": _selected_member(class_name, "Images", stem),
                "mask_member": _selected_member(class_name, "Masks", stem),
                "image": {
                    "bytes": len(image),
                    "sha256": _sha256_bytes(image),
                },
                "mask": {
                    "bytes": len(mask),
                    "sha256": _sha256_bytes(mask),
                },
            }
        )
    return {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_selected_zip_audit",
        "archive": {
            "bytes": archive.stat().st_size,
            "files": len(pairs) * 2,
            "path": str(archive),
            "sha256": _sha256(archive),
        },
        "pairing": {
            "pairs": len(pairs),
            "pairing_gate_passed": True,
        },
        "totals": {
            "pairs": len(pairs),
            "mask_integrity_gate_passed": True,
            "training_dataset_ready": False,
        },
        "pairs": records,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
        },
    }


def _write_original_archive(
    path: Path,
    selected_pairs: dict[tuple[str, str], tuple[bytes, bytes]],
) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        _write_original_pair(
            archive,
            split="training",
            subdataset="crack500",
            stem="original_a",
            payloads=selected_pairs[("Alligator Crack", "a1")],
        )
        _write_original_pair(
            archive,
            split="validation",
            subdataset="gaps384",
            stem="original_l",
            payloads=selected_pairs[("Longitudinal Crack", "l1")],
        )
        for split, subdataset, stem in (
            ("testing", "edmcrack600", "duplicate_t_test"),
            ("training", "pothole600", "duplicate_t_train"),
        ):
            _write_original_pair(
                archive,
                split=split,
                subdataset=subdataset,
                stem=stem,
                payloads=selected_pairs[("Transverse Crack", "t1")],
            )
        _write_original_pair(
            archive,
            split="testing",
            subdataset="edmcrack600",
            stem="image_only_u",
            payloads=(selected_pairs[("Transverse Crack", "t2")][0], b"other-mask"),
        )
        _write_original_pair(
            archive,
            split="testing",
            subdataset="cnr-road-dataset",
            stem="unused_cnr",
            payloads=(b"unused-cnr-image", b"unused-cnr-mask"),
        )
        _write_original_pair(
            archive,
            split="validation",
            subdataset="cracks-and-potholes-in-road",
            stem="unused_cap",
            payloads=(b"unused-cap-image", b"unused-cap-mask"),
        )
        archive.writestr("pothole-mix/README.txt", b"fixture")


def _write_original_pair(
    archive: zipfile.ZipFile,
    *,
    split: str,
    subdataset: str,
    stem: str,
    payloads: tuple[bytes, bytes],
) -> None:
    image, mask = payloads
    root = f"pothole-mix/{split}/{subdataset}"
    archive.writestr(f"{root}/images/{stem}.png", image)
    archive.writestr(f"{root}/masks/{stem}.png", mask)


def _selected_member(class_name: str, kind: str, stem: str) -> str:
    folder = {
        "Alligator Crack": "Aligator crack",
        "Longitudinal Crack": "Longitudinal crack",
        "Pothole": "Potholes",
        "Transverse Crack": "Transverse crack",
    }[class_name]
    return f"content/drive/pothole_mix/{folder}/{kind}/{stem}.png"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
