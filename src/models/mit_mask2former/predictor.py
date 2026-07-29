"""MiT-Mask2Former inference adapter for the shared detection contract."""

from __future__ import annotations

import copy
import importlib
from contextlib import nullcontext
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.pipeline.schemas import DetectionResult

from .config import prepare_mit_b0_mask2former_config
from .contracts import ROAD_DAMAGE_CLASSES, class_names_from_config
from .official_fixture import OFFICIAL_MASK2FORMER_CONFIG


class MiTMask2FormerPredictor:
    """Run one BGR frame through the plain MiT-B0 Mask2Former model."""

    def __init__(
        self,
        weights_path: str | Path,
        config: Mapping[str, Any],
        *,
        device: str | None = None,
        detector_builder: Callable[[Any, str, str], Any] | None = None,
        inference_func: Callable[[Any, np.ndarray], Any] | None = None,
        base_config_loader: Callable[[], Any] | None = None,
        autocast_context_factory: Callable[[], Any] | None = None,
    ) -> None:
        checkpoint = Path(weights_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MiT-Mask2Former checkpoint not found: {checkpoint}")

        self.class_names = class_names_from_config(config)
        predictor_config = _mapping(
            config.get("mit_mask2former"),
            "config.mit_mask2former",
        )
        self.score_threshold = _score_threshold(
            predictor_config.get("score_threshold")
        )
        image_size = _image_size(config)
        selected_device = device or _device_str(predictor_config.get("device"))
        validation_fp16 = _validation_fp16(
            predictor_config.get("validation_fp16", False)
        )

        load_base = base_config_loader or _load_base_config_loader()
        model_config = build_mit_b0_inference_config(
            load_base(),
            image_size=image_size,
            class_names=self.class_names,
        )
        build_detector = detector_builder or _load_detector_builder()
        self._inference = inference_func or _load_inference_func()
        self._autocast_context = (
            autocast_context_factory
            or _autocast_context_factory(selected_device, validation_fp16)
        )
        self.model = build_detector(model_config, str(checkpoint), selected_device)

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """Return instance masks in the input frame's original coordinates."""

        _validate_bgr_frame(frame_bgr)
        with self._autocast_context():
            result = self._inference(self.model, frame_bgr)
        instances = getattr(result, "pred_instances", None)
        if instances is None:
            raise RuntimeError("Mask2Former result does not contain pred_instances")
        if len(instances) == 0:
            return []

        arrays = _instance_arrays(instances, frame_bgr.shape[:2])
        detections: list[DetectionResult] = []
        for index in range(arrays.count):
            confidence = float(arrays.scores[index])
            if confidence < self.score_threshold:
                continue

            class_id = int(arrays.labels[index])
            if not 0 <= class_id < len(self.class_names):
                raise RuntimeError(
                    f"Mask2Former returned class ID {class_id} outside the locked schema"
                )
            mask = arrays.masks[index].astype(np.uint8, copy=True)
            mask_area = int(mask.sum())
            if mask_area == 0:
                continue
            x1, y1, x2, y2 = arrays.boxes[index]
            detections.append(
                DetectionResult(
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                    confidence=confidence,
                    mask_area=mask_area,
                    mask=mask,
                    severity={},
                )
            )
        return detections


def build_mit_b0_inference_config(
    official_config: Any,
    *,
    image_size: int,
    class_names: Sequence[str] = ROAD_DAMAGE_CLASSES,
) -> Any:
    """Adapt the pinned official config for raw-frame instance inference."""

    config = _config_copy(official_config)
    model_config, _ = prepare_mit_b0_mask2former_config(
        config,
        training_image_size=image_size,
        num_things_classes=len(class_names),
    )
    test_cfg = _mapping(model_config.get("test_cfg"), "model.test_cfg")
    _expect(test_cfg.get("panoptic_on"), False, "instance config panoptic_on")
    _expect(test_cfg.get("semantic_on"), False, "instance config semantic_on")
    _expect(test_cfg.get("instance_on"), True, "instance config instance_on")
    _expect(test_cfg.get("max_per_image"), 100, "instance max_per_image")
    config["model"] = model_config

    test_dataloader = _mutable_mapping(
        config.get("test_dataloader"),
        "test_dataloader",
    )
    dataset = _mutable_mapping(test_dataloader.get("dataset"), "test dataset")
    pipeline = dataset.get("pipeline")
    if not isinstance(pipeline, list) or len(pipeline) != 4:
        raise ValueError("official test pipeline must contain exactly four steps")
    load, resize, annotations, pack = (
        _mutable_mapping(step, f"test pipeline step {index}")
        for index, step in enumerate(pipeline)
    )
    _expect(load.get("type"), "LoadImageFromFile", "test image loader")
    _expect(resize.get("type"), "Resize", "test resize type")
    _expect(resize.get("scale"), (1333, 800), "official test resize scale")
    _expect(resize.get("keep_ratio"), True, "official test resize keep_ratio")
    _expect(
        annotations.get("type"),
        "LoadAnnotations",
        "test annotation loader",
    )
    _expect(annotations.get("with_bbox"), True, "test annotation boxes")
    _expect(annotations.get("with_mask"), True, "test annotation masks")
    _expect(pack.get("type"), "PackDetInputs", "test input packer")
    _validate_pack_meta(pack.get("meta_keys"))

    resize["scale"] = (image_size, image_size)
    # Let DetDataPreprocessor pad to its divisor without changing img_shape.
    # A pipeline Pad makes non-square masks rescale from the padded square.
    dataset["pipeline"] = [load, resize, pack]
    dataset["metainfo"] = {"classes": tuple(class_names)}
    return config


class _InstanceArrays:
    def __init__(
        self,
        *,
        boxes: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray,
    ) -> None:
        self.boxes = boxes
        self.masks = masks
        self.labels = labels
        self.scores = scores
        self.count = len(labels)


def _instance_arrays(instances: Any, frame_shape: Sequence[int]) -> _InstanceArrays:
    missing = [
        name
        for name in ("bboxes", "masks", "labels", "scores")
        if not hasattr(instances, name)
    ]
    if missing:
        raise RuntimeError(
            "Mask2Former pred_instances is missing: " + ", ".join(missing)
        )
    boxes = _to_numpy(instances.bboxes)
    masks = _to_numpy(instances.masks)
    labels = _to_numpy(instances.labels)
    scores = _to_numpy(instances.scores)
    count = len(instances)

    if boxes.shape != (count, 4):
        raise RuntimeError("Mask2Former output fields must use the same instance count")
    if labels.shape != (count,) or scores.shape != (count,):
        raise RuntimeError("Mask2Former output fields must use the same instance count")
    expected_mask_shape = (count, int(frame_shape[0]), int(frame_shape[1]))
    if masks.shape != expected_mask_shape:
        raise RuntimeError(
            "Mask2Former masks must match the original frame shape; "
            f"expected {expected_mask_shape}, observed {masks.shape}"
        )
    if masks.dtype != np.bool_:
        raise RuntimeError("Mask2Former masks must be binary boolean tensors")
    if not np.issubdtype(labels.dtype, np.integer):
        raise RuntimeError("Mask2Former class labels must be integers")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise RuntimeError("Mask2Former boxes and scores must be finite")
    return _InstanceArrays(boxes=boxes, masks=masks, labels=labels, scores=scores)


def _to_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if not callable(numpy_method):
        raise RuntimeError("Mask2Former output tensor cannot be converted to NumPy")
    return np.asarray(numpy_method())


def _image_size(config: Mapping[str, Any]) -> int:
    preprocessing = _mapping(config.get("preprocessing"), "config.preprocessing")
    image_size = preprocessing.get("input_size")
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise ValueError("config.preprocessing.input_size must be an integer")
    if image_size < 64 or image_size % 32:
        raise ValueError(
            "config.preprocessing.input_size must be at least 64 and divisible by 32"
        )
    return image_size


def _score_threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("config.mit_mask2former.score_threshold must be numeric")
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "config.mit_mask2former.score_threshold must be between 0 and 1"
        )
    return threshold


def _validation_fp16(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("config.mit_mask2former.validation_fp16 must be boolean")
    return value


def _autocast_context_factory(
    selected_device: str,
    validation_fp16: bool,
) -> Callable[[], Any]:
    if not validation_fp16 or not selected_device.startswith("cuda"):
        return nullcontext

    def autocast_context() -> Any:
        import torch

        return torch.autocast(device_type="cuda", dtype=torch.float16)

    return autocast_context


def _device_str(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return f"cuda:{value}"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("config.mit_mask2former.device must be a device ID or name")


def _validate_bgr_frame(frame: np.ndarray) -> None:
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[0] == 0
        or frame.shape[1] == 0
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        raise ValueError("BGR frame must be a non-empty uint8 array with shape HxWx3")


def _validate_pack_meta(value: Any) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("PackDetInputs meta_keys must be a sequence")
    required = {"ori_shape", "img_shape", "scale_factor"}
    if not required.issubset(set(value)):
        raise ValueError("PackDetInputs must preserve original and resized image shapes")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _mutable_mapping(value: Any, name: str) -> MutableMapping[str, Any]:
    if not isinstance(value, MutableMapping):
        raise ValueError(f"{name} must be a mutable mapping")
    return value


def _config_copy(value: Any) -> Any:
    config = copy.deepcopy(value)
    if not callable(getattr(config, "get", None)) or not hasattr(
        config, "__setitem__"
    ):
        raise ValueError("official config copy must support get and item assignment")
    return config


def _expect(observed: Any, expected: Any, name: str) -> None:
    if observed != expected:
        raise ValueError(f"{name} must be {expected!r}; observed {observed!r}")


def _load_base_config_loader() -> Callable[[], Any]:
    from mmengine.hub import get_config  # type: ignore[reportMissingImports]

    return lambda: get_config(OFFICIAL_MASK2FORMER_CONFIG)


def _load_detector_builder() -> Callable[[Any, str, str], Any]:
    from mmdet.apis import init_detector  # type: ignore[reportMissingImports]
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]

    register_all_modules(init_default_scope=True)
    importlib.import_module("src.models.mit_mask2former.backbone")

    def build(config: Any, weights: str, device: str) -> Any:
        return init_detector(config, weights, device=device)

    return build


def _load_inference_func() -> Callable[[Any, np.ndarray], Any]:
    from mmdet.apis import inference_detector  # type: ignore[reportMissingImports]

    return inference_detector
