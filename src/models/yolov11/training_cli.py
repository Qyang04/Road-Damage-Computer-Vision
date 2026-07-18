"""Command-line launcher for YOLOv11 segmentation training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import yaml

from src.data.coco_to_yolo import prepare_yolo_split_dataset, prepare_yolo_stub_dataset
from src.models.yolov11.trainer import DEFAULT_DATASET_YAML, train, train_stub


STUB_DATASET_YAML = "data/splits/yolov11_stub/dataset.yaml"


def main(
    argv: list[str] | None = None,
    *,
    prepare_stub_dataset_func: Callable[..., Path] = prepare_yolo_stub_dataset,
    prepare_split_dataset_func: Callable[..., Path] = prepare_yolo_split_dataset,
    train_func: Callable[..., Any] = train,
    train_stub_func: Callable[..., Any] = train_stub,
) -> int:
    """Run the YOLOv11 training launcher."""

    run_from_args(
        argv,
        prepare_stub_dataset_func=prepare_stub_dataset_func,
        prepare_split_dataset_func=prepare_split_dataset_func,
        train_func=train_func,
        train_stub_func=train_stub_func,
    )
    return 0


def run_from_args(
    argv: list[str] | None = None,
    *,
    prepare_stub_dataset_func: Callable[..., Path] = prepare_yolo_stub_dataset,
    prepare_split_dataset_func: Callable[..., Path] = prepare_yolo_split_dataset,
    train_func: Callable[..., Any] = train,
    train_stub_func: Callable[..., Any] = train_stub,
) -> Any:
    args = _parse_args(argv)
    config = _load_config(args.config)
    dataset_yaml_path = Path(
        args.dataset_yaml
        or (STUB_DATASET_YAML if args.mode == "stub" else DEFAULT_DATASET_YAML)
    )

    if args.mode == "stub":
        if args.prepare_only:
            raise ValueError("--prepare-only is only valid with --mode real")
        prepare_stub_dataset_func(
            config["paths"]["data_stub"],
            dataset_yaml_path.parent,
            _class_names(config),
            train_ratio=config["dataset"]["train_ratio"],
            val_ratio=config["dataset"]["val_ratio"],
            seed=config["dataset"]["random_seed"],
        )
        return train_stub_func(
            config,
            str(dataset_yaml_path),
            device_override=args.device,
        )

    prepare_split_dataset_func(
        config["paths"]["data_splits"],
        _class_names(config),
        dataset_yaml_path,
    )
    if args.prepare_only:
        return dataset_yaml_path

    return train_func(
        config,
        str(dataset_yaml_path),
        device_override=args.device,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("stub", "real"),
        required=True,
        help="Use 'stub' for B2a plumbing or 'real' after CP1 data is ready.",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--dataset-yaml",
        default=None,
        help="Dataset YAML path. Defaults to stub or real path based on --mode.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional Ultralytics device override, e.g. cpu or 0.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="For --mode real, generate YOLO labels/dataset.yaml and exit before training.",
    )
    return parser.parse_args(argv)


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def _class_names(config: dict[str, Any]) -> list[str]:
    return [
        name
        for _, name in sorted(config["classes"].items(), key=lambda item: int(item[0]))
    ]


if __name__ == "__main__":
    raise SystemExit(main())
