"""Tests for Track B YOLOv11 prediction contract."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.yolov11.predictor import YOLOv11Predictor
from src.pipeline.schemas import DetectionResult


class ArrayLike:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def cpu(self) -> "ArrayLike":
        return self

    def numpy(self) -> np.ndarray:
        return self.array


class FakeBoxes:
    def __init__(self) -> None:
        self.xyxy = ArrayLike(np.array([[10.0, 20.0, 110.0, 220.0]], dtype=np.float32))
        self.cls = ArrayLike(np.array([6], dtype=np.float32))
        self.conf = ArrayLike(np.array([0.87], dtype=np.float32))


class FakeMasks:
    def __init__(self) -> None:
        mask = np.zeros((1, 4, 4), dtype=np.float32)
        mask[0, 1:3, 1:4] = 0.75
        self.data = ArrayLike(mask)


class FakeResult:
    def __init__(self, *, with_masks: bool = True) -> None:
        self.boxes = FakeBoxes()
        self.masks = FakeMasks() if with_masks else None


class FakeYOLO:
    def __init__(self, weights_path: str) -> None:
        self.weights_path = weights_path
        self.predict_calls: list[dict] = []

    def predict(self, **kwargs):
        self.predict_calls.append(kwargs)
        return [FakeResult()]


class FakeYOLOWithoutMasks(FakeYOLO):
    def predict(self, **kwargs):
        self.predict_calls.append(kwargs)
        return [FakeResult(with_masks=False)]


def _config() -> dict:
    return {
        "classes": {
            0: "D00",
            1: "D01",
            2: "D0w0",
            3: "D10",
            4: "D11",
            5: "D20",
            6: "D40",
            7: "D43",
            8: "D44",
            9: "D50",
        },
        "yolov11": {
            "conf_threshold": 0.25,
            "iou_threshold": 0.5,
        },
    }


def test_predict_frame_returns_detection_results_with_empty_severity() -> None:
    predictor = YOLOv11Predictor("weights.pt", _config(), yolo_cls=FakeYOLO)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    detections = predictor.predict_frame(frame)

    assert len(detections) == 1
    detection = detections[0]
    assert isinstance(detection, DetectionResult)
    assert detection.bbox == (10.0, 20.0, 110.0, 220.0)
    assert detection.class_id == 6
    assert detection.class_name == "D40"
    assert detection.confidence == np.float32(0.87)
    assert detection.mask.dtype == np.uint8
    assert detection.mask_area == 6
    assert detection.severity == {}

    predict_call = predictor.model.predict_calls[0]
    assert predict_call["source"] is frame
    assert predict_call["conf"] == 0.25
    assert predict_call["iou"] == 0.5
    assert predict_call["device"] == 0
    assert predict_call["retina_masks"] is True
    assert predict_call["task"] == "segment"
    assert predict_call["verbose"] is False


def test_predict_frame_returns_empty_list_when_result_has_no_masks() -> None:
    predictor = YOLOv11Predictor("weights.pt", _config(), yolo_cls=FakeYOLOWithoutMasks)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    assert predictor.predict_frame(frame) == []


def test_predict_frame_rejects_mask_not_restored_to_original_shape() -> None:
    predictor = YOLOv11Predictor("weights.pt", _config(), yolo_cls=FakeYOLO)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    with pytest.raises(RuntimeError, match="original frame shape"):
        predictor.predict_frame(frame)
