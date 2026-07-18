"""Tests for Track B YOLOv11 training plumbing."""

from __future__ import annotations

import yaml

from src.models.yolov11.trainer import build_training_args, train, train_stub


class FakeYOLO:
    created_with: list[str] = []
    train_calls: list[dict] = []

    def __init__(self, weights_path: str) -> None:
        self.created_with.append(weights_path)

    def train(self, **kwargs):
        self.train_calls.append(kwargs)
        return {"status": "trained", "args": kwargs}


def _load_config() -> dict:
    with open("config.yaml", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def test_build_training_args_uses_locked_yolov11_config() -> None:
    config = _load_config()

    training_args = build_training_args(config, "data/stub/dataset.yaml")

    assert training_args == {
        "data": "data/stub/dataset.yaml",
        "epochs": 50,
        "imgsz": 640,
        "batch": 16,
        "lr0": 0.001,
        "lrf": 0.01,
        "optimizer": "AdamW",
        "cos_lr": True,
        "warmup_epochs": 3,
        "patience": 10,
        "iou": 0.5,
        "device": 0,
        "workers": 8,
        "project": "runs/yolov11",
        "name": "road_damage_seg",
        "save": True,
        "plots": True,
        "task": "segment",
    }


def test_train_instantiates_yolo_and_passes_training_args() -> None:
    FakeYOLO.created_with = []
    FakeYOLO.train_calls = []
    config = _load_config()

    result = train(
        config,
        dataset_yaml_path="data/stub/dataset.yaml",
        epochs_override=2,
        yolo_cls=FakeYOLO,
    )

    assert FakeYOLO.created_with == ["yolo11m-seg.pt"]
    assert FakeYOLO.train_calls[0]["data"] == "data/stub/dataset.yaml"
    assert FakeYOLO.train_calls[0]["epochs"] == 2
    assert FakeYOLO.train_calls[0]["task"] == "segment"
    assert result["status"] == "trained"


def test_train_allows_explicit_device_override_for_cpu_stub_run() -> None:
    FakeYOLO.created_with = []
    FakeYOLO.train_calls = []
    config = _load_config()

    train(
        config,
        dataset_yaml_path="data/stub/dataset.yaml",
        epochs_override=2,
        device_override="cpu",
        yolo_cls=FakeYOLO,
    )

    assert FakeYOLO.train_calls[0]["device"] == "cpu"


def test_train_stub_limits_run_to_short_plumbing_epochs() -> None:
    FakeYOLO.created_with = []
    FakeYOLO.train_calls = []
    config = _load_config()

    train_stub(config, "data/stub/dataset.yaml", yolo_cls=FakeYOLO)

    assert FakeYOLO.train_calls[0]["epochs"] == 3
    assert FakeYOLO.train_calls[0]["name"] == "road_damage_seg_stub"
