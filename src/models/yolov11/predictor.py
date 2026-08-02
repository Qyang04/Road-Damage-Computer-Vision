"""YOLOv11 segmentation inference."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.pipeline.schemas import DetectionResult


class YOLOv11Predictor:
    """Per-frame YOLOv11 segmentation predictor."""

    def __init__(
        self,
        weights_path: str | Path,
        config: dict[str, Any],
        *,
        yolo_cls: Callable[[str], Any] | None = None,
    ) -> None:
        yolo_class = yolo_cls or _load_yolo_class()
        self.model = yolo_class(str(weights_path))
        self.conf = config["yolov11"]["conf_threshold"]
        self.iou = config["yolov11"]["iou_threshold"]
        self.class_names = _resolve_class_names(self.model, config)

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """Return DetectionResult objects for one BGR frame."""

        result = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            task="segment",
            verbose=False,
        )[0]
        if result.masks is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        masks = result.masks.data.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        detections: list[DetectionResult] = []
        for box, mask, class_id, confidence in zip(
            boxes,
            masks,
            class_ids,
            confidences,
        ):
            x1, y1, x2, y2 = box
            mask_binary = (mask > 0.5).astype(np.uint8)
            # Ultralytics returns masks at its own internal (letterboxed)
            # processing resolution, not the original frame's — resize here
            # so mask/mask_area always share bbox's coordinate space (the
            # original frame), which severity scoring and any overlay
            # rendering both depend on.
            frame_h, frame_w = frame_bgr.shape[:2]
            if mask_binary.shape != (frame_h, frame_w):
                mask_binary = cv2.resize(
                    mask_binary, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST
                )
            detections.append(
                DetectionResult(
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    class_id=int(class_id),
                    class_name=_class_name(self.class_names, int(class_id)),
                    confidence=float(confidence),
                    mask_area=int(mask_binary.sum()),
                    mask=mask_binary,
                    severity={},
                )
            )

        return detections


def _resolve_class_names(model: Any, config: dict[str, Any]) -> list[str]:
    """Prefer the class names the loaded checkpoint was actually trained
    with (exposed by Ultralytics as `model.names`) over config.yaml's
    taxonomy, so a checkpoint trained on a different class set is never
    mislabeled. Falls back to config.yaml when the model exposes nothing
    (e.g. a test double standing in for YOLO).
    """

    model_names = getattr(model, "names", None)
    if isinstance(model_names, dict) and model_names:
        return [model_names[key] for key in sorted(model_names, key=int)]
    if isinstance(model_names, (list, tuple)) and model_names:
        return list(model_names)
    return _class_names(config)


def _class_names(config: dict[str, Any]) -> list[str]:
    classes = config["classes"]
    return [classes[key] for key in sorted(classes, key=int)]


def _class_name(class_names: list[str], class_id: int) -> str:
    if 0 <= class_id < len(class_names):
        return class_names[class_id]
    return str(class_id)


def _load_yolo_class() -> Callable[[str], Any]:
    from ultralytics import YOLO

    return YOLO
