"""Tests for YOLOv11 visual spot-check helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.models.yolov11.spot_check import run_visual_spot_check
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
