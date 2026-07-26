"""Tests for the MiT-Mask2Former frame prediction contract."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.models.mit_mask2former.contracts import ROAD_DAMAGE_CLASSES
from src.models.mit_mask2former.predictor import (
    MiTMask2FormerPredictor,
    build_mit_b0_inference_config,
)
from src.pipeline.schemas import DetectionResult


class ArrayLike:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def detach(self) -> "ArrayLike":
        return self

    def cpu(self) -> "ArrayLike":
        return self

    def numpy(self) -> np.ndarray:
        return self.array


class FakeInstances:
    def __init__(
        self,
        *,
        boxes: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray,
    ) -> None:
        self.bboxes = ArrayLike(boxes)
        self.masks = ArrayLike(masks)
        self.labels = ArrayLike(labels)
        self.scores = ArrayLike(scores)

    def __len__(self) -> int:
        return len(self.labels.array)


class FakeResult:
    def __init__(self, instances: FakeInstances) -> None:
        self.pred_instances = instances


class DetectorRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, str, str]] = []
        self.model = object()

    def __call__(self, config: Any, weights: str, device: str) -> object:
        self.calls.append((config, weights, device))
        return self.model


class InferenceRecorder:
    def __init__(self, result: FakeResult) -> None:
        self.result = result
        self.calls: list[tuple[object, np.ndarray]] = []

    def __call__(self, model: object, frame: np.ndarray) -> FakeResult:
        self.calls.append((model, frame))
        return self.result


class ContextRecorder:
    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0

    def __call__(self) -> "ContextRecorder":
        return self

    def __enter__(self) -> None:
        self.entered += 1

    def __exit__(self, *args: object) -> None:
        self.exited += 1


class ConfigLike:
    """Minimal MMEngine Config behavior without requiring framework imports."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def __deepcopy__(self, memo: dict[int, Any]) -> "ConfigLike":
        return ConfigLike(copy.deepcopy(self.data, memo))

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


def _project_config() -> dict[str, Any]:
    return {
        "classes": {index: name for index, name in enumerate(ROAD_DAMAGE_CLASSES)},
        "preprocessing": {"input_size": 640},
        "mit_mask2former": {"score_threshold": 0.05, "device": 0},
    }


def _official_config() -> dict[str, Any]:
    return {
        "model": {
            "type": "Mask2Former",
            "data_preprocessor": {
                "type": "DetDataPreprocessor",
                "batch_augments": [
                    {
                        "type": "BatchFixedSizePad",
                        "size": (1024, 1024),
                        "pad_mask": True,
                    }
                ],
            },
            "backbone": {
                "type": "ResNet",
                "depth": 50,
                "init_cfg": {
                    "type": "Pretrained",
                    "checkpoint": "torchvision://resnet50",
                },
            },
            "panoptic_head": {
                "type": "Mask2FormerHead",
                "in_channels": [256, 512, 1024, 2048],
                "strides": [4, 8, 16, 32],
                "feat_channels": 256,
                "out_channels": 256,
                "num_things_classes": 80,
                "num_stuff_classes": 0,
                "num_queries": 100,
                "num_transformer_feat_level": 3,
                "pixel_decoder": {"type": "MSDeformAttnPixelDecoder"},
                "loss_cls": {"class_weight": [1.0] * 80 + [0.1]},
            },
            "panoptic_fusion_head": {
                "type": "MaskFormerFusionHead",
                "num_things_classes": 80,
                "num_stuff_classes": 0,
            },
            "test_cfg": {
                "panoptic_on": False,
                "semantic_on": False,
                "instance_on": True,
                "max_per_image": 100,
            },
        },
        "test_dataloader": {
            "dataset": {
                "type": "CocoDataset",
                "pipeline": [
                    {"type": "LoadImageFromFile", "to_float32": True},
                    {
                        "type": "Resize",
                        "scale": (1333, 800),
                        "keep_ratio": True,
                    },
                    {
                        "type": "LoadAnnotations",
                        "with_bbox": True,
                        "with_mask": True,
                    },
                    {
                        "type": "PackDetInputs",
                        "meta_keys": (
                            "img_id",
                            "img_path",
                            "ori_shape",
                            "img_shape",
                            "scale_factor",
                        ),
                    },
                ],
            }
        },
    }


def _instances(
    height: int,
    width: int,
    *,
    labels: tuple[int, ...] = (0, 6),
    scores: tuple[float, ...] = (0.91, 0.01),
) -> FakeInstances:
    count = len(labels)
    masks = np.zeros((count, height, width), dtype=bool)
    if count:
        masks[0, 1:3, 2:6] = True
    if count > 1:
        masks[1, 4:6, 3:5] = True
    boxes = np.asarray(
        [(2.0, 1.0, 6.0, 3.0), (3.0, 4.0, 5.0, 6.0)][:count],
        dtype=np.float32,
    ).reshape(count, 4)
    return FakeInstances(
        boxes=boxes,
        masks=masks,
        labels=np.asarray(labels, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float32),
    )


def _predictor(
    tmp_path: Path,
    result: FakeResult,
    *,
    project_config: dict[str, Any] | None = None,
    official_config: dict[str, Any] | None = None,
    autocast_context_factory: Any | None = None,
) -> tuple[MiTMask2FormerPredictor, DetectorRecorder, InferenceRecorder]:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"fixture")
    detector = DetectorRecorder()
    inference = InferenceRecorder(result)
    predictor = MiTMask2FormerPredictor(
        checkpoint,
        project_config or _project_config(),
        detector_builder=detector,
        inference_func=inference,
        base_config_loader=lambda: official_config or _official_config(),
        autocast_context_factory=autocast_context_factory,
    )
    return predictor, detector, inference


def test_build_inference_config_is_instance_only_and_frame_safe() -> None:
    official = _official_config()
    original = copy.deepcopy(official)

    config = build_mit_b0_inference_config(official, image_size=640)

    assert official == original
    assert config["model"]["backbone"] == {
        "type": "MiTB0Backbone",
        "init_cfg": None,
        "with_cp": False,
    }
    assert config["model"]["test_cfg"] == {
        "panoptic_on": False,
        "semantic_on": False,
        "instance_on": True,
        "max_per_image": 100,
    }
    pipeline = config["test_dataloader"]["dataset"]["pipeline"]
    assert [step["type"] for step in pipeline] == [
        "LoadImageFromFile",
        "Resize",
        "Pad",
        "PackDetInputs",
    ]
    assert pipeline[1] == {
        "type": "Resize",
        "scale": (640, 640),
        "keep_ratio": True,
    }
    assert pipeline[2] == {
        "type": "Pad",
        "size": (640, 640),
        "pad_val": {"img": 0, "masks": 0, "seg": 255},
    }
    assert config["test_dataloader"]["dataset"]["metainfo"] == {
        "classes": ROAD_DAMAGE_CLASSES
    }


def test_build_inference_config_accepts_mmengine_config_protocol() -> None:
    official = ConfigLike(_official_config())

    config = build_mit_b0_inference_config(official, image_size=640)

    assert isinstance(config, ConfigLike)
    assert config["model"]["backbone"]["type"] == "MiTB0Backbone"


def test_project_config_declares_provisional_predictor_settings() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["mit_mask2former"]["score_threshold"] == 0.05
    assert config["mit_mask2former"]["device"] == 0


@pytest.mark.parametrize("height,width", [(64, 64), (48, 80)])
def test_predict_frame_preserves_original_square_and_non_square_shape(
    tmp_path: Path,
    height: int,
    width: int,
) -> None:
    predictor, detector, inference = _predictor(
        tmp_path,
        FakeResult(_instances(height, width)),
    )
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    detections = predictor.predict_frame(frame)

    assert len(detections) == 1
    detection = detections[0]
    assert isinstance(detection, DetectionResult)
    assert detection.bbox == (2.0, 1.0, 6.0, 3.0)
    assert detection.class_id == 0
    assert detection.class_name == "D00"
    assert detection.confidence == pytest.approx(0.91)
    assert detection.mask.shape == (height, width)
    assert detection.mask.dtype == np.uint8
    assert detection.mask_area == 8
    assert detection.severity == {}
    assert inference.calls == [(detector.model, frame)]


def test_predict_frame_skips_empty_mask_queries(tmp_path: Path) -> None:
    project_config = _project_config()
    project_config["mit_mask2former"]["score_threshold"] = 0.0
    instances = _instances(
        64,
        64,
        labels=(0, 1),
        scores=(0.91, 0.0),
    )
    instances.masks.array[1] = False
    predictor, _, _ = _predictor(
        tmp_path,
        FakeResult(instances),
        project_config=project_config,
    )

    detections = predictor.predict_frame(np.zeros((64, 64, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].class_id == 0
    assert detections[0].mask_area == 8


def test_predictor_builds_locked_config_checkpoint_and_device(tmp_path: Path) -> None:
    predictor, detector, _ = _predictor(
        tmp_path,
        FakeResult(_instances(64, 64, labels=(), scores=())),
    )

    assert predictor.predict_frame(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    built_config, weights, device = detector.calls[0]
    assert built_config["model"]["panoptic_head"]["num_things_classes"] == 10
    assert built_config["model"]["panoptic_fusion_head"]["num_stuff_classes"] == 0
    assert Path(weights).name == "model.pth"
    assert device == "cuda:0"


def test_predictor_uses_validation_fp16_context_for_large_image_safety(
    tmp_path: Path,
) -> None:
    project_config = _project_config()
    project_config["mit_mask2former"]["validation_fp16"] = True
    context = ContextRecorder()
    predictor, _, _ = _predictor(
        tmp_path,
        FakeResult(_instances(64, 64, labels=(), scores=())),
        project_config=project_config,
        autocast_context_factory=context,
    )

    assert predictor.predict_frame(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    assert context.entered == 1
    assert context.exited == 1


def test_predictor_builds_member_dataset_class_contract(tmp_path: Path) -> None:
    member_classes = ("Pothole", "Manhole", "Alligator Crack", "Patch")
    project_config = _project_config()
    project_config["classes"] = {
        index: name for index, name in enumerate(member_classes)
    }
    predictor, detector, _ = _predictor(
        tmp_path,
        FakeResult(_instances(64, 64, labels=(3,), scores=(0.9,))),
        project_config=project_config,
    )

    detections = predictor.predict_frame(np.zeros((64, 64, 3), dtype=np.uint8))

    assert detections[0].class_name == "Patch"
    built_config = detector.calls[0][0]
    assert built_config["model"]["panoptic_head"]["num_things_classes"] == 4
    assert built_config["test_dataloader"]["dataset"]["metainfo"] == {
        "classes": member_classes
    }


def test_predict_frame_rejects_wrong_sized_framework_mask(tmp_path: Path) -> None:
    predictor, _, _ = _predictor(
        tmp_path,
        FakeResult(_instances(32, 32, labels=(0,), scores=(0.9,))),
    )

    with pytest.raises(RuntimeError, match="original frame shape"):
        predictor.predict_frame(np.zeros((48, 80, 3), dtype=np.uint8))


def test_predict_frame_rejects_misaligned_instance_fields(tmp_path: Path) -> None:
    instances = _instances(64, 64, labels=(0,), scores=(0.9,))
    instances.bboxes = ArrayLike(np.zeros((2, 4), dtype=np.float32))
    predictor, _, _ = _predictor(tmp_path, FakeResult(instances))

    with pytest.raises(RuntimeError, match="same instance count"):
        predictor.predict_frame(np.zeros((64, 64, 3), dtype=np.uint8))


def test_predict_frame_rejects_unknown_class_id(tmp_path: Path) -> None:
    predictor, _, _ = _predictor(
        tmp_path,
        FakeResult(_instances(64, 64, labels=(10,), scores=(0.9,))),
    )

    with pytest.raises(RuntimeError, match="class ID 10"):
        predictor.predict_frame(np.zeros((64, 64, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((0, 64, 3), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
    ],
)
def test_predict_frame_rejects_invalid_bgr_frame(
    tmp_path: Path,
    frame: np.ndarray,
) -> None:
    predictor, _, _ = _predictor(
        tmp_path,
        FakeResult(_instances(64, 64, labels=(), scores=())),
    )

    with pytest.raises(ValueError, match="BGR frame"):
        predictor.predict_frame(frame)


def test_predictor_rejects_project_class_schema_drift(tmp_path: Path) -> None:
    project_config = _project_config()
    project_config["classes"].pop(1)

    with pytest.raises(ValueError, match="contiguous"):
        _predictor(
            tmp_path,
            FakeResult(_instances(64, 64, labels=(), scores=())),
            project_config=project_config,
        )


def test_predictor_rejects_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        MiTMask2FormerPredictor(
            tmp_path / "missing.pth",
            _project_config(),
            detector_builder=DetectorRecorder(),
            inference_func=InferenceRecorder(
                FakeResult(_instances(64, 64, labels=(), scores=()))
            ),
            base_config_loader=_official_config,
        )
