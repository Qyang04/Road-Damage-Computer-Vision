"""Mask R-CNN inference.

Needs to return the same DetectionResult fields as Lui's YOLO predictor so
geotagging/eval/dashboard don't have to care which model produced a
detection. severity is left empty on purpose, that gets filled in later by
Track D's severity.py.

Using MMDetection (mmdet) here, not Detectron2. mmdet/mmengine imports are
passed in as function args instead of imported at the top, so the frame ->
DetectionResult logic can be unit tested without mmdet actually installed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.models.maskrcnn.mm_config import (
    BASE_CONFIG,
    apply_model_overrides,
    class_names as _class_names,
    load_base_config,
    set_image_scale,
)
from src.pipeline.schemas import DetectionResult


__all__ = ["BASE_CONFIG", "MaskRCNNPredictor"]


class MaskRCNNPredictor:
    """Runs Mask R-CNN on one frame at a time."""

    def __init__(
        self,
        weights_path: str | Path,
        config: dict[str, Any],
        *,
        device: str | None = None,
        detector_builder: Callable[[Any, str, str], Any] | None = None,
        inference_func: Callable[[Any, np.ndarray], Any] | None = None,
        base_config_loader: Callable[[], Any] | None = None,
        score_threshold: float | None = None,
    ) -> None:
        mrcnn = config["maskrcnn"]
        self.score_threshold = (
            float(score_threshold) if score_threshold is not None else mrcnn["score_threshold"]
        )
        self.class_names = _class_names(config)

        # real mmdet functions unless a test hands us fakes
        build_detector = detector_builder or _load_detector_builder()
        self._inference = inference_func or _load_inference_func()

        # rebuild the model config from config.yaml instead of trusting
        # whatever got saved alongside the checkpoint
        model_cfg = _build_inference_cfg(config, base_config_loader=base_config_loader)
        device = device if device is not None else _device_str(mrcnn["device"])
        self.model = build_detector(model_cfg, str(weights_path), device)

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """Return DetectionResult objects for one BGR frame."""

        result = self._inference(self.model, frame_bgr)
        instances = result.pred_instances
        # nothing detected, or a masks head that didn't produce anything - bail early
        if len(instances) == 0 or not hasattr(instances, "masks"):
            return []

        # off the tensors and into plain numpy so the rest of this is framework-agnostic
        boxes = instances.bboxes.cpu().numpy()
        masks = instances.masks.cpu().numpy()
        class_ids = instances.labels.cpu().numpy().astype(int)
        confidences = instances.scores.cpu().numpy()

        detections: list[DetectionResult] = []
        for box, mask, class_id, confidence in zip(
            boxes,
            masks,
            class_ids,
            confidences,
        ):
            # mmdet's internal NMS/score_thr already ran, but double check against
            # our own locked threshold in case the model config didn't pick it up
            if confidence < self.score_threshold:
                continue
            x1, y1, x2, y2 = box
            # collapse the soft mask into a clean 0/1 mask
            mask_binary = (mask > 0.5).astype(np.uint8)
            mask_area = int(mask_binary.sum())
            if mask_area == 0:
                continue
            detections.append(
                DetectionResult(
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    class_id=int(class_id),
                    class_name=_class_name(self.class_names, int(class_id)),
                    confidence=float(confidence),
                    mask_area=mask_area,
                    mask=mask_binary,
                    severity={},
                )
            )

        return detections


def _build_inference_cfg(
    config: dict[str, Any],
    *,
    base_config_loader: Callable[[], Any] | None = None,
) -> Any:
    """Build the model config the checkpoint expects, straight from config.yaml.

    Doesn't touch anything written during training, so the predictor only
    needs the weights file to run.
    """

    cfg = load_base_config(base_config_loader)

    # swap the base config's 80 COCO classes for our 10 damage classes and
    # apply the score/NMS thresholds locked in config.yaml
    apply_model_overrides(cfg, config)

    # The base config resizes to COCO's 1333x800. The weights were trained at
    # the locked 640 square input, and inference_detector builds its pipeline
    # from test_dataloader.dataset.pipeline, so both have to be moved to 640 —
    # otherwise every frame is fed to the model at a scale it never saw, and
    # the FPS that CP4's select_model() compares is measured at the wrong size.
    img_size = config["preprocessing"]["input_size"]
    set_image_scale(cfg.test_pipeline, img_size)
    cfg.test_dataloader.dataset.pipeline = cfg.test_pipeline
    return cfg


def _device_str(device: int | str) -> str:
    # config.yaml stores device as a plain int, mmdet wants "cuda:0" style strings
    if isinstance(device, int):
        return f"cuda:{device}"
    return device


def _class_name(names: list[str], class_id: int) -> str:
    # fall back to the raw id if the model predicts something out of range
    if 0 <= class_id < len(names):
        return names[class_id]
    return str(class_id)


def _load_detector_builder() -> Callable[[Any, str, str], Any]:
    from mmdet.apis import init_detector

    def build(model_cfg: Any, weights: str, device: str) -> Any:
        return init_detector(model_cfg, weights, device=device)

    return build


def _load_inference_func() -> Callable[[Any, np.ndarray], Any]:
    from mmdet.apis import inference_detector

    return inference_detector
