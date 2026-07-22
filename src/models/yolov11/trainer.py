"""YOLOv11 segmentation training entry points."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


DEFAULT_DATASET_YAML = "data/splits/dataset.yaml"
DEFAULT_PROJECT = "runs/yolov11"
DEFAULT_RUN_NAME = "road_damage_seg"
STUB_RUN_NAME = "road_damage_seg_stub"
STUB_EPOCHS = 3


def build_training_args(
    config: dict[str, Any],
    dataset_yaml_path: str | Path = DEFAULT_DATASET_YAML,
    *,
    epochs_override: int | None = None,
    device_override: int | str | None = None,
    project: str = DEFAULT_PROJECT,
    run_name: str = DEFAULT_RUN_NAME,
) -> dict[str, Any]:
    """Build the Ultralytics train() keyword arguments from config.yaml."""

    yolo_cfg = config["yolov11"]
    return {
        "data": str(dataset_yaml_path),
        "epochs": epochs_override
        if epochs_override is not None
        else yolo_cfg["epochs"],
        "imgsz": yolo_cfg["imgsz"],
        "batch": yolo_cfg["batch_size"],
        "lr0": yolo_cfg["lr0"],
        "lrf": yolo_cfg["lrf"],
        "optimizer": yolo_cfg["optimizer"],
        "cos_lr": yolo_cfg["cos_lr"],
        "warmup_epochs": yolo_cfg["warmup_epochs"],
        "patience": yolo_cfg["patience"],
        "iou": yolo_cfg["iou_threshold"],
        "device": device_override
        if device_override is not None
        else yolo_cfg["device"],
        "workers": yolo_cfg["workers"],
        "project": project,
        "name": run_name,
        "save": True,
        "plots": True,
        "task": "segment",
    }


def train(
    config: dict[str, Any],
    dataset_yaml_path: str | Path = DEFAULT_DATASET_YAML,
    *,
    epochs_override: int | None = None,
    device_override: int | str | None = None,
    run_name: str = DEFAULT_RUN_NAME,
    yolo_cls: Callable[[str], Any] | None = None,
) -> Any:
    """Run YOLOv11 segmentation training and return Ultralytics results."""

    yolo_cfg = config["yolov11"]
    yolo_class = yolo_cls or _load_yolo_class()
    model = yolo_class(f"{yolo_cfg['model_variant']}.pt")
    return model.train(
        **build_training_args(
            config,
            dataset_yaml_path,
            epochs_override=epochs_override,
            device_override=device_override,
            run_name=run_name,
        )
    )


def train_stub(
    config: dict[str, Any],
    dataset_yaml_path: str | Path,
    *,
    device_override: int | str | None = None,
    yolo_cls: Callable[[str], Any] | None = None,
) -> Any:
    """Run the short B2a stub plumbing train pass."""

    return train(
        config,
        dataset_yaml_path=dataset_yaml_path,
        epochs_override=STUB_EPOCHS,
        device_override=device_override,
        run_name=STUB_RUN_NAME,
        yolo_cls=yolo_cls,
    )


def _load_yolo_class() -> Callable[[str], Any]:
    from ultralytics import YOLO

    return YOLO
