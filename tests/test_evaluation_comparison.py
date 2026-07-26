"""Tests for consolidation of comparable segmentation reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.evaluation.reporting import consolidate_evaluation_reports, main


def test_consolidation_keeps_mit_as_research_row_and_applies_locked_two_model_rule(
    tmp_path: Path,
) -> None:
    yolo = _write_report(tmp_path, "yolo", mAP50=0.70, fps=35.0)
    maskrcnn = _write_report(tmp_path, "maskrcnn", mAP50=0.73, fps=12.0)
    mit = _write_report(tmp_path, "mit", mAP50=0.75, fps=8.0)

    result = consolidate_evaluation_reports(
        [yolo, maskrcnn, mit],
        output_dir=tmp_path / "comparison",
        yolo_model_name="yolo",
        maskrcnn_model_name="maskrcnn",
        delta_ap50_threshold=0.05,
        min_yolo_fps=30.0,
    )

    assert result["selection"] == {
        "policy": "locked-yolo-vs-maskrcnn",
        "winner": "YOLOv11-seg",
        "hybrid_status": "research-only",
    }
    assert [row["model"] for row in result["rows"]] == [
        "yolo",
        "maskrcnn",
        "mit",
    ]
    assert result["per_class"]["yolo"]["Pothole"] == {
        "mask_AP50": pytest.approx(0.70),
        "mask_AP50_95": pytest.approx(0.60),
    }
    assert json.loads(
        (tmp_path / "comparison" / "comparison.json").read_text(encoding="utf-8")
    ) == result
    with (tmp_path / "comparison" / "comparison.csv").open(
        encoding="utf-8",
        newline="",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [row["model"] for row in rows] == ["yolo", "maskrcnn", "mit"]
    with (tmp_path / "comparison" / "per_class_ap.csv").open(
        encoding="utf-8",
        newline="",
    ) as csv_file:
        per_class_rows = list(csv.DictReader(csv_file))
    assert per_class_rows[0]["class_name"] == "Pothole"
    assert {row["model"] for row in per_class_rows} == {
        "yolo",
        "maskrcnn",
        "mit",
    }


def test_consolidation_rejects_reports_from_different_test_annotations(
    tmp_path: Path,
) -> None:
    yolo = _write_report(tmp_path, "yolo", mAP50=0.70, fps=35.0)
    maskrcnn = _write_report(
        tmp_path,
        "maskrcnn",
        mAP50=0.73,
        fps=12.0,
        annotation_sha256="different",
    )

    with pytest.raises(ValueError, match="same dataset"):
        consolidate_evaluation_reports(
            [yolo, maskrcnn],
            output_dir=tmp_path / "comparison",
            yolo_model_name="yolo",
            maskrcnn_model_name="maskrcnn",
            delta_ap50_threshold=0.05,
            min_yolo_fps=30.0,
        )


def test_reporting_cli_handles_success_and_missing_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    yolo = _write_report(tmp_path, "yolov11-seg", mAP50=0.70, fps=35.0)
    maskrcnn = _write_report(tmp_path, "maskrcnn", mAP50=0.73, fps=12.0)
    output_dir = tmp_path / "comparison"

    assert main([str(yolo), str(maskrcnn), "--output-dir", str(output_dir)]) == 0
    assert "Consolidated 2" in capsys.readouterr().out

    assert (
        main(
            [
                str(yolo),
                str(tmp_path / "missing.json"),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 2
    )
    assert "not found" in capsys.readouterr().err


def _write_report(
    root: Path,
    model: str,
    *,
    mAP50: float,
    fps: float,
    annotation_sha256: str = "same-annotations",
) -> Path:
    path = root / f"{model}.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": {"name": model},
                "dataset": {
                    "annotation_sha256": annotation_sha256,
                    "classes": ["Pothole", "Patch"],
                    "images_evaluated": 20,
                },
                "coco_mask_metrics": {
                    "mask_mAP50": mAP50,
                    "mask_mAP50_95": mAP50 - 0.1,
                    "per_class": {
                        "Pothole": {
                            "mask_AP50": mAP50,
                            "mask_AP50_95": mAP50 - 0.1,
                        },
                        "Patch": {
                            "mask_AP50": None,
                            "mask_AP50_95": None,
                        },
                    },
                },
                "operating_point_metrics": {
                    "precision": 0.5,
                    "recall": 0.6,
                    "f1": 0.545,
                    "mean_iou": 0.7,
                },
                "runtime": {
                    "fps_batch1": fps,
                    "median_latency_ms": 1000 / fps,
                    "p95_latency_ms": 1200 / fps,
                    "peak_vram_mib": 1000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    return path
