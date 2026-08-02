"""YOLOv11 segmentation inference."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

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
        self.device = config["yolov11"].get("device", 0)
        self.class_names = _resolve_class_names(self.model, config)

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """Return DetectionResult objects for one BGR frame."""

        result = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            retina_masks=True,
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
            if mask_binary.shape != frame_bgr.shape[:2]:
                raise RuntimeError(
                    "YOLO mask was not restored to the original frame shape; "
                    f"expected {frame_bgr.shape[:2]}, observed {mask_binary.shape}"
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
    """Validate the checkpoint taxonomy against the configured class order."""

    configured_names = _class_names(config)
    model_names = getattr(model, "names", None)
    if isinstance(model_names, dict) and model_names:
        normalized_names: dict[int, str] = {}
        for raw_class_id, name in model_names.items():
            try:
                class_id = int(raw_class_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "YOLO checkpoint class IDs must be integers; "
                    f"observed {raw_class_id!r}"
                ) from exc
            if class_id in normalized_names:
                raise ValueError(
                    "YOLO checkpoint class IDs must be unique after normalization"
                )
            normalized_names[class_id] = str(name)

        expected_ids = list(range(len(configured_names)))
        observed_ids = sorted(normalized_names)
        if observed_ids != expected_ids:
            raise ValueError(
                "YOLO checkpoint class IDs must be contiguous and zero-based; "
                f"expected {expected_ids}, observed {observed_ids}"
            )
        checkpoint_names = [normalized_names[class_id] for class_id in expected_ids]
    elif isinstance(model_names, (list, tuple)) and model_names:
        checkpoint_names = [str(name) for name in model_names]
    else:
        return configured_names

    if checkpoint_names != configured_names:
        raise ValueError(
            "YOLO checkpoint class names do not match project config; "
            f"checkpoint={checkpoint_names}, configured={configured_names}"
        )
    return configured_names


def _class_names(config: dict[str, Any]) -> list[str]:
    classes = config["classes"]
    return [classes[key] for key in sorted(classes, key=int)]


def _class_name(class_names: list[str], class_id: int) -> str:
    if 0 <= class_id < len(class_names):
        return class_names[class_id]
    return str(class_id)


def _load_yolo_class() -> Callable[[str], Any]:
    from ultralytics import YOLO  # type: ignore[reportMissingImports]

    return YOLO
