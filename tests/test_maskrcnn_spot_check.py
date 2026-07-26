"""Tests for the C5 Mask R-CNN visual spot-check helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.models.maskrcnn.spot_check import print_summary, run_spot_check
from src.pipeline.schemas import DetectionResult


def _detection(class_name: str, class_id: int, confidence: float) -> DetectionResult:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:30] = 1
    return DetectionResult(
        bbox=(10.0, 10.0, 30.0, 20.0),
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        mask_area=int(mask.sum()),
        mask=mask,
        severity={},
    )


class FabricatedPredictor:
    def __init__(self, detections: list[DetectionResult]) -> None:
        self._detections = detections

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        return self._detections


def _write_images(image_dir: Path, count: int) -> None:
    image_dir.mkdir(parents=True)
    for index in range(count):
        frame = np.full((64, 64, 3), 120, dtype=np.uint8)
        cv2.imwrite(str(image_dir / f"test_{index:03d}.jpg"), frame)


def test_run_spot_check_writes_previews_and_flags_focus_classes(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "out"
    _write_images(image_dir, 3)
    predictor = FabricatedPredictor(
        [
            _detection("Alligator Crack", 2, 0.9),
            _detection("Pothole", 0, 0.8),
            _detection("Manhole", 1, 0.7),
        ]
    )

    summary = run_spot_check(predictor, image_dir, output_dir, max_images=2)

    assert len(summary) == 2
    for row in summary:
        assert Path(row["output"]).is_file()
        assert row["detections"] == 3
        assert [name for name, _, _ in row["focus"]] == [
            "Alligator Crack",
            "Pothole",
        ]


def test_run_spot_check_with_no_detections(tmp_path):
    image_dir = tmp_path / "images"
    _write_images(image_dir, 1)

    summary = run_spot_check(
        FabricatedPredictor([]), image_dir, tmp_path / "out", max_images=None
    )

    assert summary[0]["detections"] == 0
    assert summary[0]["focus"] == []


def test_print_summary_lists_focus_rows(tmp_path, capsys):
    image_dir = tmp_path / "images"
    _write_images(image_dir, 1)
    summary = run_spot_check(
        FabricatedPredictor([_detection("Pothole", 0, 0.85)]),
        image_dir,
        tmp_path / "out",
    )

    print_summary(summary)
    output = capsys.readouterr().out

    assert "Pothole" in output
    assert "conf=0.85" in output


def test_print_summary_warns_when_no_focus_detections(capsys):
    print_summary([{"image": "a.jpg", "detections": 0, "classes": {}, "focus": []}])

    output = capsys.readouterr().out
    assert "Alligator Crack/Pothole" in output
    assert "widen max_images" in output
