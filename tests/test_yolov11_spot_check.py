"""Tests for YOLOv11 visual spot-check helpers."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.models.yolov11.spot_check import run_from_args, run_visual_spot_check
from src.pipeline.schemas import DetectionResult


class FakePredictor:
    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        mask[2:8, 3:9] = 1
        return [
            DetectionResult(
                bbox=(3.0, 2.0, 9.0, 8.0),
                class_id=6,
                class_name="D40",
                confidence=0.87,
                mask_area=int(mask.sum()),
                mask=mask,
                severity={},
            )
        ]


def test_run_visual_spot_check_writes_annotated_images_and_summary(
    tmp_path: Path,
) -> None:
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "spot_check"
    image_dir.mkdir()
    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(image_dir / "sample.jpg"), image)

    summary = run_visual_spot_check(
        FakePredictor(), image_dir, output_dir, max_images=1
    )

    annotated_path = output_dir / "sample_spot_check.jpg"
    assert annotated_path.is_file()
    assert summary == [
        {
            "image": "sample.jpg",
            "output": str(annotated_path),
            "detections": 1,
            "classes": {"D40": 1},
        }
    ]

    annotated = cv2.imread(str(annotated_path))
    assert annotated is not None
    assert not np.array_equal(annotated, image)


def test_run_visual_spot_check_handles_empty_image_directory(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "spot_check"
    image_dir.mkdir()

    assert run_visual_spot_check(FakePredictor(), image_dir, output_dir) == []


def test_run_from_args_writes_summary_json_without_real_ultralytics(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    weights_path = tmp_path / "best.pt"
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "spot_check"
    image_dir.mkdir()
    cv2.imwrite(str(image_dir / "sample.jpg"), np.full((16, 16, 3), 120, dtype=np.uint8))
    weights_path.write_bytes(b"fake weights")
    config_path.write_text(
        yaml.safe_dump(
            {
                "classes": {6: "D40"},
                "yolov11": {"conf_threshold": 0.25, "iou_threshold": 0.5},
            }
        ),
        encoding="utf-8",
    )

    summary = run_from_args(
        [
            "--config",
            str(config_path),
            "--weights",
            str(weights_path),
            "--image-dir",
            str(image_dir),
            "--output-dir",
            str(output_dir),
            "--max-images",
            "1",
        ],
        predictor_factory=lambda _weights, _config: FakePredictor(),
    )

    summary_path = output_dir / "summary.json"
    assert summary_path.is_file()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert summary[0]["detections"] == 1
