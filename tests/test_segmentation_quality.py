"""Tests for the read-only source segmentation geometry audit."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from scripts.check_segmentation_quality import main
from src.data.segmentation_quality import audit_raw_annotations, format_audit_json


def test_audit_classifies_irregular_polygon_and_closed_exact_rectangle(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    annotation_path = _write_coco(
        raw_dir,
        source="uag_road_damage",
        split="train",
        annotations=[
            _annotation(1, [[10, 10, 30, 10, 20, 30]], bbox=[10, 10, 20, 20]),
            _annotation(
                2,
                [[40, 10, 70, 10, 70, 30, 40, 30, 40, 10]],
                bbox=[40, 10, 30, 20],
            ),
        ],
    )
    source_bytes = annotation_path.read_bytes()

    report = audit_raw_annotations(raw_dir)

    assert annotation_path.read_bytes() == source_bytes
    assert report["inputs"][0]["sha256"] == hashlib.sha256(source_bytes).hexdigest()
    metrics = report["totals"]
    assert metrics["annotations"] == 2
    assert metrics["polygon_annotations"] == 2
    assert metrics["polygon_parts"] == 2
    assert metrics["valid_polygon_parts"] == 2
    assert metrics["invalid_polygon_parts"] == 0
    assert metrics["exact_bbox_rectangles"] == 1
    assert metrics["listed_vertex_histogram"] == {"3": 1, "5": 1}
    assert metrics["canonical_vertex_histogram"] == {"3": 1, "4": 1}
    rectangle_finding = next(
        finding
        for finding in report["findings"]
        if finding["code"] == "exact_bbox_rectangle"
    )
    assert rectangle_finding["annotation_id"] == 2
    assert rectangle_finding["polygon_index"] == 0


def test_audit_reports_invalid_polygon_reasons_without_aborting(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(
        raw_dir,
        annotations=[
            _annotation(1, [[0, 0, 10]]),
            _annotation(2, [[0, 0, math.nan, 0, 10, 10]]),
            _annotation(3, [[-1, 0, 10, 0, 10, 10]]),
            _annotation(4, [[0, 0, 10, 10, 20, 20]]),
            _annotation(5, [[0, 0, 100, 0, 100, 80, 0, 80]]),
        ],
    )

    report = audit_raw_annotations(raw_dir)

    assert report["totals"]["invalid_polygon_parts"] == 4
    codes = {finding["code"] for finding in report["findings"]}
    assert {
        "odd_coordinate_count",
        "non_finite_coordinate",
        "out_of_frame_coordinate",
        "zero_area_polygon",
    } <= codes
    assert "NaN" not in format_audit_json(report)


def test_audit_distinguishes_multipart_polygon_and_rle(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(
        raw_dir,
        annotations=[
            _annotation(
                1,
                [
                    [0, 0, 10, 0, 0, 10],
                    [20, 20, 30, 20, 20, 30],
                ],
                bbox=[0, 0, 30, 30],
            ),
            _annotation(2, {"size": [80, 100], "counts": [8000]}),
        ],
    )

    report = audit_raw_annotations(raw_dir)
    metrics = report["totals"]

    assert metrics["annotations"] == 2
    assert metrics["polygon_annotations"] == 1
    assert metrics["multipart_annotations"] == 1
    assert metrics["polygon_parts"] == 2
    assert metrics["rle_annotations"] == 1
    assert metrics["invalid_polygon_parts"] == 0


def test_mixed_validity_multipart_suppresses_rectangle_and_coverage_evidence(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(
        raw_dir,
        annotations=[
            _annotation(
                1,
                [
                    [0, 0, 20, 0, 20, 20, 0, 20, 0, 0],
                    [0, 0, 10],
                ],
                bbox=[0, 0, 20, 20],
            )
        ],
    )

    metrics = audit_raw_annotations(raw_dir)["totals"]

    assert metrics["valid_polygon_parts"] == 1
    assert metrics["invalid_polygon_parts"] == 1
    assert metrics["eligible_rectangle_parts"] == 0
    assert metrics["exact_bbox_rectangles"] == 0
    assert metrics["coverage_observations"] == 0


def test_audit_reports_empty_segmentation_and_unknown_image(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(
        raw_dir,
        annotations=[
            _annotation(1, []),
            _annotation(2, [[0, 0, 10, 0, 0, 10]], image_id=999),
            {
                "id": 3,
                "image_id": 1,
                "category_id": 0,
                "bbox": [0, 0, 10, 10],
            },
        ],
    )

    report = audit_raw_annotations(raw_dir)

    assert report["totals"]["empty_segmentations"] == 1
    assert report["totals"]["missing_segmentations"] == 1
    codes = [finding["code"] for finding in report["findings"]]
    assert "unknown_image_id" in codes
    assert "empty_segmentation" in codes
    assert "missing_segmentation" in codes


def test_audit_rejects_duplicate_image_category_and_annotation_ids(
    tmp_path: Path,
) -> None:
    for duplicate_key in ("images", "categories", "annotations"):
        raw_dir = tmp_path / duplicate_key / "raw"
        annotation_path = _write_coco(
            raw_dir,
            annotations=[_annotation(1, [[0, 0, 10, 0, 0, 10]])],
        )
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        coco[duplicate_key].append(dict(coco[duplicate_key][0]))
        annotation_path.write_text(json.dumps(coco), encoding="utf-8")

        try:
            audit_raw_annotations(raw_dir)
        except ValueError as exc:
            assert f"Duplicate {duplicate_key} id" in str(exc)
        else:
            raise AssertionError(f"Expected duplicate {duplicate_key} to fail")


def test_audit_output_is_deterministic_grouped_and_hashes_exact_bytes(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    finder_path = _write_coco(
        raw_dir,
        source="finder_road_damage",
        split="valid",
        category_id=6,
        category_name="D40",
        annotations=[_annotation(2, [[0, 0, 10, 0, 0, 10]], category_id=6)],
    )
    _write_coco(
        raw_dir,
        source="uag_road_damage",
        split="train",
        category_id=0,
        category_name="D00",
        annotations=[_annotation(1, [[0, 0, 10, 0, 0, 10]])],
    )

    first = audit_raw_annotations(raw_dir)
    second = audit_raw_annotations(raw_dir)

    assert first == second
    assert format_audit_json(first) == format_audit_json(second)
    assert "generated_at" not in first
    assert [entry["path"] for entry in first["inputs"]] == [
        "finder_road_damage/valid/_annotations.coco.json",
        "uag_road_damage/train/_annotations.coco.json",
    ]
    assert first["inputs"][0]["sha256"] == hashlib.sha256(
        finder_path.read_bytes()
    ).hexdigest()
    assert [
        (group["source"], group["split"], group["category_id"])
        for group in first["groups"]
    ] == [
        ("finder_road_damage", "valid", 6),
        ("uag_road_damage", "train", 0),
    ]


def test_audit_fails_when_no_source_annotations_exist(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    try:
        audit_raw_annotations(raw_dir)
    except FileNotFoundError as exc:
        assert "_annotations.coco.json" in str(exc)
    else:
        raise AssertionError("Expected a missing-input failure")


def test_cli_writes_report_without_overwriting_existing_output(
    tmp_path: Path,
    capsys,
) -> None:
    raw_dir = tmp_path / "raw"
    _write_coco(raw_dir, annotations=[_annotation(1, [[0, 0, 10, 0, 0, 10]])])
    output_path = tmp_path / "reports" / "audit.json"

    assert main(["--raw-dir", str(raw_dir), "--output", str(output_path)]) == 0
    assert json.loads(output_path.read_text(encoding="utf-8"))["schema_version"] == "1.0"
    assert "[OK] Audited 1 COCO file(s)" in capsys.readouterr().out

    original_output = output_path.read_bytes()
    assert main(["--raw-dir", str(raw_dir), "--output", str(output_path)]) == 2
    assert output_path.read_bytes() == original_output
    assert "already exists" in capsys.readouterr().err


def test_cli_rejects_input_as_output_and_leaves_malformed_run_without_output(
    tmp_path: Path,
    capsys,
) -> None:
    raw_dir = tmp_path / "raw"
    annotation_path = _write_coco(
        raw_dir,
        annotations=[_annotation(1, [[0, 0, 10, 0, 0, 10]])],
    )
    source_bytes = annotation_path.read_bytes()

    assert main(["--raw-dir", str(raw_dir), "--output", str(annotation_path)]) == 2
    assert annotation_path.read_bytes() == source_bytes
    assert "same as an input" in capsys.readouterr().err

    raw_output = raw_dir / "audit.json"
    assert main(["--raw-dir", str(raw_dir), "--output", str(raw_output)]) == 2
    assert not raw_output.exists()
    assert "inside the raw dataset directory" in capsys.readouterr().err

    annotation_path.write_text("{not valid json", encoding="utf-8")
    output_path = tmp_path / "audit.json"
    assert main(["--raw-dir", str(raw_dir), "--output", str(output_path)]) == 2
    assert not output_path.exists()
    assert "Invalid JSON" in capsys.readouterr().err


def _annotation(
    annotation_id: int,
    segmentation,
    *,
    image_id: int = 1,
    category_id: int = 0,
    bbox: list[float] | None = None,
) -> dict:
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": segmentation,
        "bbox": bbox or [0, 0, 20, 20],
        "area": 100,
        "iscrowd": 0,
    }


def _write_coco(
    raw_dir: Path,
    *,
    source: str = "uag_road_damage",
    split: str = "train",
    annotations: list[dict],
    category_id: int = 0,
    category_name: str = "D00",
) -> Path:
    destination = raw_dir / source / split / "_annotations.coco.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "image.jpg",
                        "width": 100,
                        "height": 80,
                    }
                ],
                "categories": [{"id": category_id, "name": category_name}],
                "annotations": annotations,
            },
            allow_nan=True,
        ),
        encoding="utf-8",
    )
    return destination
