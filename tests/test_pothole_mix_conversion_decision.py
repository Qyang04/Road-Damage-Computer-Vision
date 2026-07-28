"""Tests for the evidence-bound Pothole-Mix conversion-policy decision."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]

from scripts.record_pothole_mix_conversion_decision import main
from src.data.pothole_mix_conversion_decision import (
    record_pothole_mix_conversion_decision,
)


FINAL_CLASSES = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)


def test_decision_freezes_proxy_rule_and_quarantines_only_over_capacity(
    tmp_path: Path,
) -> None:
    evidence = _write_comparison_evidence(tmp_path)
    before = _tree_hashes(evidence["comparison_dir"])

    report = record_pothole_mix_conversion_decision(
        comparison_report_path=evidence["report"],
        comparison_manifest_path=evidence["manifest"],
        comparison_review_archive_path=evidence["archive"],
        comparison_review_archive_sha256=_sha256(evidence["archive"]),
        accept_current_seven_pixel_conversion=True,
        accept_proxy_instance_rule=True,
        output_dir=tmp_path / "decision",
    )

    assert _tree_hashes(evidence["comparison_dir"]) == before
    assert report["mode"] == "read_only_pothole_mix_conversion_policy_decision"
    assert report["taxonomy"]["class_order"] == list(FINAL_CLASSES)
    assert report["conversion_policy"] == {
        "accepted": True,
        "background_rule": "most_common_mask_colour",
        "contour_retrieval": "external_only",
        "current_merge_gap_px": 7,
        "instance_definition": (
            "each external contour after seven-pixel elliptical dilation and "
            "minimum-area filtering is one proxy instance"
        ),
        "instance_identity": "proxy_not_human_annotated",
        "min_area": 64.0,
        "raw_mask_semantics": "binary_class_mask_without_instance_identity",
    }
    assert report["summary"] == {
        "candidate_pairs": 3,
        "comparison_pairs": 4,
        "conversion_policy_frozen": True,
        "flagged_dropped_raw_pixels": 1,
        "proxy_instance_definition_frozen": True,
        "quarantined_over_capacity": 1,
        "training_dataset_ready": False,
    }
    assert [item["disposition"] for item in report["pair_decisions"]] == [
        "candidate",
        "quarantined",
        "candidate",
        "candidate",
    ]
    assert report["pair_decisions"][0]["review_flags"] == [
        "current_conversion_dropped_raw_pixels"
    ]
    assert report["pair_decisions"][1]["reasons"] == [
        "current_instances_exceed_query_capacity"
    ]
    assert report["read_only"] == {
        "archive_members_extracted": 0,
        "dataset_outputs_written": 0,
        "images_modified": 0,
        "masks_modified": 0,
        "split_files_modified": 0,
    }
    output = tmp_path / "decision"
    assert (output / "conversion_policy_decision_manifest.json").is_file()
    assert (output / "summary.md").is_file()
    assert not list(output.rglob("annotations.json"))
    assert not list(output.rglob("dataset.yaml"))


@pytest.mark.parametrize(
    ("accept_conversion", "accept_proxy", "message"),
    (
        (False, True, "seven-pixel conversion"),
        (True, False, "proxy-instance rule"),
    ),
)
def test_both_explicit_acceptances_are_required(
    tmp_path: Path,
    accept_conversion: bool,
    accept_proxy: bool,
    message: str,
) -> None:
    evidence = _write_comparison_evidence(tmp_path)

    with pytest.raises(ValueError, match=message):
        record_pothole_mix_conversion_decision(
            comparison_report_path=evidence["report"],
            comparison_manifest_path=evidence["manifest"],
            comparison_review_archive_path=evidence["archive"],
            comparison_review_archive_sha256=_sha256(evidence["archive"]),
            accept_current_seven_pixel_conversion=accept_conversion,
            accept_proxy_instance_rule=accept_proxy,
            output_dir=tmp_path / "decision",
        )

    assert not (tmp_path / "decision").exists()


def test_stale_or_unsafe_review_evidence_is_rejected_atomically(
    tmp_path: Path,
) -> None:
    evidence = _write_comparison_evidence(tmp_path)
    manifest = _read_json(evidence["manifest"])
    manifest["comparison"]["sha256"] = "0" * 64
    _write_json(evidence["manifest"], manifest)

    with pytest.raises(ValueError, match="comparison report SHA-256"):
        _record(evidence, tmp_path / "decision")
    assert not (tmp_path / "decision").exists()

    evidence = _write_comparison_evidence(tmp_path / "unsafe")
    unsafe = tmp_path / "escape.txt"
    unsafe.write_text("unsafe", encoding="utf-8")
    with tarfile.open(evidence["archive"], "w:gz") as archive:
        archive.add(
            evidence["comparison_dir"],
            arcname=evidence["comparison_dir"].name,
        )
        archive.add(unsafe, arcname="../escape.txt")

    with pytest.raises(ValueError, match="unsafe path"):
        _record(
            evidence,
            tmp_path / "unsafe-decision",
            archive_sha256=_sha256(evidence["archive"]),
        )
    assert not (tmp_path / "unsafe-decision").exists()


def test_cli_publishes_the_read_only_decision(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _write_comparison_evidence(tmp_path)
    output = tmp_path / "decision"

    exit_code = main(
        [
            "--comparison-report",
            str(evidence["report"]),
            "--comparison-manifest",
            str(evidence["manifest"]),
            "--comparison-review-archive",
            str(evidence["archive"]),
            "--comparison-review-archive-sha256",
            _sha256(evidence["archive"]),
            "--accept-current-seven-pixel-conversion",
            "--accept-proxy-instance-rule",
            "--output-dir",
            str(output),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Pothole-Mix conversion policy recorded" in captured.out
    assert "candidate pairs: 3" in captured.out
    assert "quarantined over capacity: 1" in captured.out
    assert "Training dataset ready: NO" in captured.out


def _record(
    evidence: dict[str, Path],
    output: Path,
    *,
    archive_sha256: str | None = None,
) -> dict:
    return record_pothole_mix_conversion_decision(
        comparison_report_path=evidence["report"],
        comparison_manifest_path=evidence["manifest"],
        comparison_review_archive_path=evidence["archive"],
        comparison_review_archive_sha256=(
            archive_sha256 or _sha256(evidence["archive"])
        ),
        accept_current_seven_pixel_conversion=True,
        accept_proxy_instance_rule=True,
        output_dir=output,
    )


def _write_comparison_evidence(root: Path) -> dict[str, Path]:
    comparison_dir = root / "comparison"
    preview_dir = comparison_dir / "galleries"
    preview_dir.mkdir(parents=True)
    previews = {}
    for index, class_name in enumerate(FINAL_CLASSES):
        preview = preview_dir / f"sample-{index}.png"
        preview.write_bytes(f"reviewed-preview-{class_name}".encode())
        previews[class_name] = preview

    pairs = [
        _pair("Alligator Crack", "a1", instances=40, dropped=3),
        _pair("Alligator Crack", "a2", instances=101),
        _pair("Longitudinal Crack", "l1", instances=3),
        _pair("Transverse Crack", "t1", instances=1),
    ]
    report = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_crack_conversion_comparison",
        "taxonomy": {
            "class_order": list(FINAL_CLASSES),
            "class_ids": {
                class_name: index
                for index, class_name in enumerate(FINAL_CLASSES)
            },
        },
        "parameters": {
            "min_area": 64.0,
            "without_dilation_merge_gap_px": 1,
            "current_merge_gap_px": 7,
            "query_capacity": 100,
            "comparison_scope": (
                "selected_source_pairs_not_current_split_polygons"
            ),
        },
        "summary": {
            "comparison_completed": True,
            "excluded_pothole_pairs": 2,
            "instance_definition_frozen": False,
            "pairs": len(pairs),
            "training_dataset_ready": False,
        },
        "classes": [
            {
                "canonical_class": class_name,
                "pairs": sum(
                    pair["canonical_class"] == class_name for pair in pairs
                ),
            }
            for class_name in FINAL_CLASSES
        ],
        "pairs": pairs,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
        },
    }
    report_path = comparison_dir / "comparison_report.json"
    _write_json(report_path, report)
    manifest = {
        "schema_version": "1.0",
        "mode": "pothole_mix_crack_conversion_comparison_gallery",
        "comparison": {
            "path": "comparison_report.json",
            "sha256": _sha256(report_path),
        },
        "selection": {
            "diagnostic_only": True,
            "samples_per_class": 1,
            "seed": 42,
            "strategy": "metric-extremes-then-deterministic-fill",
        },
        "samples": [
            {
                "canonical_class": class_name,
                "canonical_stem": stem,
                "sample_kind": "typical",
                "flags": [],
                "image_member": f"{class_name}/Images/{stem}.png",
                "mask_member": f"{class_name}/Masks/{stem}.png",
                "preview": previews[class_name]
                .relative_to(comparison_dir)
                .as_posix(),
                "preview_sha256": _sha256(previews[class_name]),
            }
            for class_name, stem in zip(FINAL_CLASSES, ("a1", "l1", "t1"))
        ],
        "summary": {
            "classes": 3,
            "previews": 3,
            "training_dataset_ready": False,
        },
    }
    manifest_path = comparison_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    (comparison_dir / "summary.md").write_text("reviewed\n", encoding="utf-8")
    archive_path = root / "comparison.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(comparison_dir, arcname=comparison_dir.name)
    return {
        "archive": archive_path,
        "comparison_dir": comparison_dir,
        "manifest": manifest_path,
        "report": report_path,
    }


def _pair(
    class_name: str,
    stem: str,
    *,
    instances: int,
    dropped: int = 0,
) -> dict:
    flags = []
    if instances > 100:
        flags.append("current_instances_over_query_capacity")
    if dropped:
        flags.append("current_conversion_dropped_raw_pixels")
    return {
        "canonical_class": class_name,
        "canonical_stem": stem,
        "image_member": f"{class_name}/Images/{stem}.png",
        "mask_member": f"{class_name}/Masks/{stem}.png",
        "current_conversion": {
            "instances": instances,
            "dropped_raw_pixels": dropped,
        },
        "comparison": {
            "dilation_added_pixels": 1,
            "instance_delta_from_dilation": -1,
            "flags": flags,
        },
    }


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


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
