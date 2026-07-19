"""Tests for deterministic source ground-truth segmentation previews."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.generate_segmentation_gt_gallery import main
from src.data.segmentation_gallery import (
    generate_ground_truth_gallery,
    render_ground_truth_preview,
)
from src.data.segmentation_quality import audit_raw_annotations, format_audit_json


def test_gallery_selects_exact_high_coverage_and_irregular_per_group(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    annotation_path = _write_coco(
        raw_dir,
        source="finder_road_damage",
        split="train",
        categories=[(1, "D00"), (6, "D40")],
        annotations=[
            _annotation(
                1,
                image_id=1,
                category_id=1,
                segmentation=[[4, 4, 20, 4, 20, 20, 4, 20, 4, 4]],
                bbox=[4, 4, 16, 16],
            ),
            _annotation(
                2,
                image_id=2,
                category_id=1,
                segmentation=[[4, 4, 20, 4, 20, 20, 5, 20]],
                bbox=[4, 4, 16, 16],
            ),
            _annotation(
                3,
                image_id=3,
                category_id=1,
                segmentation=[[4, 4, 20, 4, 4, 20]],
                bbox=[4, 4, 16, 16],
            ),
            _annotation(
                4,
                image_id=1,
                category_id=6,
                segmentation=[[24, 4, 40, 4, 40, 20, 24, 20]],
                bbox=[24, 4, 16, 16],
            ),
        ],
        image_names=["one.png", "two.png", "three.png"],
    )
    audit_path = _write_audit(raw_dir, tmp_path / "audit.json")
    output_dir = tmp_path / "gallery"

    manifest = generate_ground_truth_gallery(raw_dir, audit_path, output_dir)

    selected = {
        (sample["category_name"], sample["sample_kind"]): sample
        for sample in manifest["samples"]
    }
    assert selected[("D00", "high_coverage")]["annotation_id"] == 1
    assert selected[("D00", "high_coverage")]["exact_bbox_rectangle"] is True
    assert selected[("D00", "irregular_candidate")]["annotation_id"] == 3
    assert selected[("D40", "high_coverage")]["annotation_id"] == 4
    assert {
        (entry["category_name"], entry["sample_kind"])
        for entry in manifest["unavailable"]
    } == {("D40", "irregular_candidate")}
    assert manifest["summary"] == {
        "groups": 2,
        "previews": 3,
        "unavailable_buckets": 1,
    }
    assert annotation_path.is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "summary.md").is_file()


def test_render_preview_preserves_original_and_separates_polygon_from_bbox() -> None:
    image = np.full((24, 32, 3), 120, dtype=np.uint8)
    original = image.copy()
    annotation = _annotation(
        7,
        image_id=1,
        category_id=1,
        segmentation=[[8, 8, 16, 8, 8, 16]],
        bbox=[5, 5, 16, 14],
    )
    annotation_before = json.loads(json.dumps(annotation))

    preview = render_ground_truth_preview(
        image,
        annotation,
        label="D00 irregular_candidate coverage=0.143",
    )

    assert np.array_equal(image, original)
    assert annotation == annotation_before
    assert preview.shape == (24, 64, 3)
    assert np.array_equal(preview[:, :32], original)
    right = preview[:, 32:]
    assert not np.array_equal(right[10, 10], original[10, 10])
    assert not np.array_equal(right[5, 20], original[5, 20])
    assert np.array_equal(right[22, 30], original[22, 30])


def test_gallery_is_deterministic_collision_safe_and_read_only(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    source_paths = [
        _write_coco(
            raw_dir,
            source=source,
            split=split,
            categories=[(1, "same/name")],
            annotations=[
                _annotation(
                    1,
                    image_id=1,
                    category_id=1,
                    segmentation=[[4, 4, 20, 4, 20, 20, 4, 20]],
                    bbox=[4, 4, 16, 16],
                )
            ],
            image_names=["frame.png"],
        )
        for source, split in (("source_a", "train"), ("source_b", "valid"))
    ]
    source_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths
    }
    image_paths = sorted(raw_dir.rglob("frame.png"))
    image_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in image_paths
    }
    audit_path = _write_audit(raw_dir, tmp_path / "audit.json")

    first = generate_ground_truth_gallery(raw_dir, audit_path, tmp_path / "gallery_a")
    second = generate_ground_truth_gallery(raw_dir, audit_path, tmp_path / "gallery_b")

    assert first == second
    previews = [sample["preview"] for sample in first["samples"]]
    assert len(previews) == len(set(previews)) == 2
    assert all(not Path(path).is_absolute() for path in previews)
    assert all(path.endswith(".png") for path in previews)
    for path, digest in source_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    for path, digest in image_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert (tmp_path / "gallery_a" / "summary.md").read_bytes() == (
        tmp_path / "gallery_b" / "summary.md"
    ).read_bytes()
    assert [
        hashlib.sha256((tmp_path / "gallery_a" / path).read_bytes()).hexdigest()
        for path in previews
    ] == [sample["preview_sha256"] for sample in first["samples"]]


def test_gallery_uses_canonical_audit_hash_across_json_formatting(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(raw_dir)
    audit = audit_raw_annotations(raw_dir)
    canonical_path = tmp_path / "canonical.json"
    compact_path = tmp_path / "compact.json"
    canonical_path.write_text(format_audit_json(audit), encoding="utf-8")
    compact_path.write_text(
        json.dumps(audit, sort_keys=False, separators=(",", ":")),
        encoding="utf-8",
    )

    canonical = generate_ground_truth_gallery(
        raw_dir, canonical_path, tmp_path / "canonical_gallery"
    )
    compact = generate_ground_truth_gallery(
        raw_dir, compact_path, tmp_path / "compact_gallery"
    )

    assert canonical == compact
    assert (tmp_path / "canonical_gallery" / "summary.md").read_bytes() == (
        tmp_path / "compact_gallery" / "summary.md"
    ).read_bytes()


def test_gallery_cli_writes_manifest_and_concise_summary(
    tmp_path: Path,
    capsys,
) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(
        raw_dir,
        annotations=[
            _annotation(
                1,
                image_id=1,
                category_id=1,
                segmentation=[[4, 4, 20, 4, 20, 20, 4, 20]],
                bbox=[4, 4, 16, 16],
            )
        ],
    )
    audit_path = _write_audit(raw_dir, tmp_path / "audit.json")
    output_dir = tmp_path / "gallery"

    assert (
        main(
            [
                "--raw-dir",
                str(raw_dir),
                "--audit-json",
                str(audit_path),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["previews"] == 1
    assert "No source or annotation is accepted or rejected" in (
        output_dir / "summary.md"
    ).read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "[OK] Rendered 1 ground-truth preview(s)" in captured.out
    assert "Manifest:" in captured.out
    assert captured.err == ""


def test_gallery_cli_rejects_audit_hash_mismatch_without_partial_output(
    tmp_path: Path,
    capsys,
) -> None:
    raw_dir = tmp_path / "raw"
    annotation_path = _write_coco(raw_dir)
    audit_path = _write_audit(raw_dir, tmp_path / "audit.json")
    annotation_path.write_bytes(annotation_path.read_bytes() + b"\n")
    output_dir = tmp_path / "gallery"

    assert (
        main(
            [
                "--raw-dir",
                str(raw_dir),
                "--audit-json",
                str(audit_path),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 2
    )

    assert not output_dir.exists()
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_gallery_rejects_tampered_audit_evidence(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(raw_dir)
    original_audit = audit_raw_annotations(raw_dir)

    tampered_reports = []
    findings_tampered = json.loads(json.dumps(original_audit))
    findings_tampered["findings"] = []
    tampered_reports.append(findings_tampered)

    groups_tampered = json.loads(json.dumps(original_audit))
    groups_tampered["groups"] = []
    tampered_reports.append(groups_tampered)

    totals_tampered = json.loads(json.dumps(original_audit))
    totals_tampered["totals"]["annotations"] += 1
    tampered_reports.append(totals_tampered)

    for index, report in enumerate(tampered_reports):
        audit_path = tmp_path / f"tampered_{index}.json"
        audit_path.write_text(format_audit_json(report), encoding="utf-8")
        output_dir = tmp_path / f"gallery_{index}"

        try:
            generate_ground_truth_gallery(raw_dir, audit_path, output_dir)
        except ValueError as exc:
            assert "does not match a fresh audit" in str(exc)
        else:
            raise AssertionError("Expected tampered audit evidence to be rejected")
        assert not output_dir.exists()


def test_gallery_cli_missing_selected_image_publishes_nothing(
    tmp_path: Path,
    capsys,
) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(raw_dir, write_images=False)
    audit_path = _write_audit(raw_dir, tmp_path / "audit.json")
    output_dir = tmp_path / "gallery"

    assert (
        main(
            [
                "--raw-dir",
                str(raw_dir),
                "--audit-json",
                str(audit_path),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 2
    )

    assert not output_dir.exists()
    assert not list(tmp_path.glob(".gallery.tmp-*"))
    assert "Missing selected source image" in capsys.readouterr().err


def test_gallery_cli_rejects_output_inside_raw_dataset(tmp_path: Path, capsys) -> None:
    raw_dir = tmp_path / "raw"
    annotation_path = _write_coco(raw_dir)
    source_bytes = annotation_path.read_bytes()
    audit_path = _write_audit(raw_dir, tmp_path / "audit.json")

    assert (
        main(
            [
                "--raw-dir",
                str(raw_dir),
                "--audit-json",
                str(audit_path),
                "--output-dir",
                str(raw_dir / "gallery"),
            ]
        )
        == 2
    )

    assert annotation_path.read_bytes() == source_bytes
    assert not (raw_dir / "gallery").exists()
    assert "inside the raw dataset directory" in capsys.readouterr().err


def _write_audit(raw_dir: Path, destination: Path) -> Path:
    destination.write_text(
        format_audit_json(audit_raw_annotations(raw_dir)),
        encoding="utf-8",
    )
    return destination


def _write_coco(
    raw_dir: Path,
    *,
    source: str = "uag_road_damage",
    split: str = "train",
    categories: list[tuple[int, str]] | None = None,
    annotations: list[dict] | None = None,
    image_names: list[str] | None = None,
    write_images: bool = True,
) -> Path:
    destination = raw_dir / source / split / "_annotations.coco.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    names = image_names or ["image.png"]
    images = [
        {"id": index, "file_name": name, "width": 48, "height": 32}
        for index, name in enumerate(names, start=1)
    ]
    destination.write_text(
        json.dumps(
            {
                "images": images,
                "categories": [
                    {"id": category_id, "name": category_name}
                    for category_id, category_name in (categories or [(1, "D00")])
                ],
                "annotations": annotations
                if annotations is not None
                else [
                    _annotation(
                        1,
                        image_id=1,
                        category_id=1,
                        segmentation=[[4, 4, 20, 4, 20, 20, 4, 20]],
                        bbox=[4, 4, 16, 16],
                    )
                ],
            }
        ),
        encoding="utf-8",
    )
    if write_images:
        for index, name in enumerate(names, start=1):
            image_path = destination.parent / name
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image = np.full((32, 48, 3), 80 + index, dtype=np.uint8)
            assert cv2.imwrite(str(image_path), image)
    return destination


def _annotation(
    annotation_id: int,
    *,
    image_id: int,
    category_id: int,
    segmentation: list[list[int]],
    bbox: list[int],
) -> dict:
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": segmentation,
        "bbox": bbox,
        "area": 1,
        "iscrowd": 0,
    }
