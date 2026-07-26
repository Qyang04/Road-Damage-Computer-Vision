"""Tests for the Mask R-CNN predictor's DetectionResult contract (no mmdet)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from src.models.maskrcnn.predictor import MaskRCNNPredictor
from src.pipeline.schemas import DetectionResult


class _Node:
    def __getattr__(self, name):
        value = _Node()
        setattr(self, name, value)
        return value


def _fake_base_cfg() -> _Node:
    cfg = _Node()
    cfg.test_pipeline = [
        {"type": "LoadImageFromFile"},
        {"type": "Resize", "scale": (1333, 800), "keep_ratio": True},
    ]
    return cfg


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = np.asarray(array)

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class FakeInstances:
    def __init__(self, bboxes, scores, labels, masks=None) -> None:
        self.bboxes = FakeTensor(bboxes)
        self.scores = FakeTensor(scores)
        self.labels = FakeTensor(labels)
        if masks is not None:
            self.masks = FakeTensor(masks)
        self._count = len(np.asarray(bboxes))

    def __len__(self) -> int:
        return self._count


class FakeResult:
    def __init__(self, instances: FakeInstances) -> None:
        self.pred_instances = instances


@pytest.fixture()
def config() -> dict:
    with open("config.yaml", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def _make_predictor(config, instances, *, capture=None):
    def fake_builder(model_cfg, weights, device):
        if capture is not None:
            capture["cfg"] = model_cfg
            capture["weights"] = weights
            capture["device"] = device
        return "fake-model"

    def fake_inference(model, frame):
        return FakeResult(instances)

    return MaskRCNNPredictor(
        "runs/maskrcnn/phase2/model_final.pth",
        config,
        detector_builder=fake_builder,
        inference_func=fake_inference,
        base_config_loader=_fake_base_cfg,
    )


def test_predict_frame_matches_day0_detection_result_contract(config):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=np.float32)
    mask[100:200, 100:300] = 1.0
    instances = FakeInstances(
        bboxes=[[100.0, 100.0, 300.0, 200.0]],
        scores=[0.87],
        labels=[0],
        masks=[mask],
    )

    detections = _make_predictor(config, instances).predict_frame(frame)

    assert len(detections) == 1
    det = detections[0]
    assert isinstance(det, DetectionResult)
    assert det.bbox == (100.0, 100.0, 300.0, 200.0)
    assert all(isinstance(v, float) for v in det.bbox)
    assert det.class_id == 0
    assert det.class_name == config["classes"][0]
    assert det.confidence == pytest.approx(0.87)
    assert det.mask.shape == frame.shape[:2]
    assert det.mask.dtype == np.uint8
    assert set(np.unique(det.mask)) <= {0, 1}
    assert det.mask_area == 100 * 200
    assert det.severity == {}


def test_predict_frame_filters_below_locked_score_threshold(config):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    masks = np.zeros((2, 64, 64), dtype=np.float32)
    masks[:, :8, :8] = 1.0
    instances = FakeInstances(
        bboxes=[[0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 8.0, 8.0]],
        scores=[0.04, 0.5],
        labels=[0, 1],
        masks=masks,
    )

    detections = _make_predictor(config, instances).predict_frame(frame)

    assert [det.class_name for det in detections] == [config["classes"][1]]
    for det in detections:
        assert det.mask.shape == frame.shape[:2]


def test_predict_frame_skips_scored_empty_masks(config):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    masks = np.zeros((2, 64, 64), dtype=np.float32)
    masks[1, :8, :8] = 1.0
    instances = FakeInstances(
        bboxes=[[0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 8.0, 8.0]],
        scores=[0.9, 0.8],
        labels=[0, 1],
        masks=masks,
    )

    detections = _make_predictor(config, instances).predict_frame(frame)

    assert [det.class_name for det in detections] == [config["classes"][1]]
    assert detections[0].mask_area == 64


def test_predict_frame_returns_empty_for_no_instances(config):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    instances = FakeInstances(bboxes=[], scores=[], labels=[])

    assert _make_predictor(config, instances).predict_frame(frame) == []


def test_inference_cfg_uses_locked_classes_thresholds_and_input_size(config):
    capture: dict = {}
    instances = FakeInstances(bboxes=[], scores=[], labels=[])
    _make_predictor(config, instances, capture=capture)

    cfg = capture["cfg"]
    assert cfg.model.roi_head.bbox_head.num_classes == len(config["classes"])
    assert cfg.model.roi_head.mask_head.num_classes == len(config["classes"])
    assert cfg.model.test_cfg.rcnn.score_thr == 0.05
    assert cfg.model.test_cfg.rcnn.nms.iou_threshold == 0.5

    # trained at the locked 640 square — inference must not fall back to
    # the base config's COCO 1333x800 scale
    resize = next(
        transform for transform in cfg.test_pipeline if transform["type"] == "Resize"
    )
    assert resize["scale"] == (640, 640)
    assert cfg.test_dataloader.dataset.pipeline is cfg.test_pipeline

    assert capture["weights"] == "runs/maskrcnn/phase2/model_final.pth"
    assert capture["device"] == "cuda:0"
