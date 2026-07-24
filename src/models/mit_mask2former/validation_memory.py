"""Largest-image validation-memory gate for MiT-B0 Mask2Former."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dataset import InstanceDatasetSpec, inspect_coco_dataset
from .full_training import build_full_training_config
from .official_fixture import OFFICIAL_MASK2FORMER_CONFIG
from .pretrained import verify_mit_b0_checkpoint_file
from .trainer import CheckpointVerifier


BYTES_PER_GIB = 1024**3
BYTES_PER_MIB = 1024**2
FP32_BYTES = 4
FP16_BYTES = 2
REQUIRED_VRAM_HEADROOM_PERCENT = 10.0


@dataclass(frozen=True)
class ValidationMemoryRuntime:
    """Injectable OpenMMLab and CUDA boundary for the memory gate."""

    torch: Any
    load_config: Callable[[str], Any]
    build_runner: Callable[[Any], Any]


def build_validation_memory_config(
    official_config: Any,
    project_config: Mapping[str, Any],
    train_spec: InstanceDatasetSpec,
    *,
    validation_spec: InstanceDatasetSpec,
    image_id: int,
    pretrained_checkpoint: str | Path,
    work_dir: str | Path,
    checkpoint_verifier: CheckpointVerifier = verify_mit_b0_checkpoint_file,
) -> tuple[Any, dict[str, object]]:
    """Build a validation-only config targeting one original-resolution image."""

    config, full_evidence = build_full_training_config(
        official_config,
        project_config,
        train_spec,
        validation_spec=validation_spec,
        pretrained_checkpoint=pretrained_checkpoint,
        work_dir=work_dir,
        checkpoint_verifier=checkpoint_verifier,
    )
    inspect_coco_dataset(
        validation_spec,
        image_id=image_id,
    )
    selected_dataset_index, width, height = _image_record(
        validation_spec,
        image_id=image_id,
    )
    query_count = _positive_integer(
        _mapping(
            _mapping(config.get("model"), "model").get("panoptic_head"),
            "model.panoptic_head",
        ).get("num_queries"),
        "model.panoptic_head.num_queries",
    )

    val_dataloader = _mutable_mapping(
        config.get("val_dataloader"),
        "val_dataloader",
    )
    validation_dataset = _mutable_mapping(
        val_dataloader.get("dataset"),
        "val_dataloader.dataset",
    )
    validation_dataset["indices"] = [selected_dataset_index]
    val_dataloader["num_workers"] = 0
    val_dataloader["persistent_workers"] = False

    config["train_dataloader"] = None
    config["train_cfg"] = None
    config["optim_wrapper"] = None
    config["param_scheduler"] = None
    config["val_cfg"] = {"type": "ValLoop", "fp16": True}
    default_hooks = dict(_mapping(config.get("default_hooks"), "default_hooks"))
    default_hooks.pop("checkpoint", None)
    config["default_hooks"] = default_hooks
    config["test_dataloader"] = None
    config["test_cfg"] = None
    config["test_evaluator"] = None
    config["load_from"] = None
    config["resume"] = False

    pixel_count = width * height
    return config, {
        **full_evidence,
        "mode": "validation_memory_gate",
        "image_id": image_id,
        "selected_dataset_index": selected_dataset_index,
        "original_shape": [height, width],
        "pixel_count": pixel_count,
        "query_count": query_count,
        "estimated_fp32_query_masks_gib": _query_mask_gib(
            query_count,
            pixel_count,
            bytes_per_value=FP32_BYTES,
        ),
        "estimated_fp16_query_masks_gib": _query_mask_gib(
            query_count,
            pixel_count,
            bytes_per_value=FP16_BYTES,
        ),
        "training_amp_enabled": False,
        "validation_fp16_enabled": True,
    }


def execute_validation_memory_gate(
    project_config: Mapping[str, Any],
    train_spec: InstanceDatasetSpec,
    *,
    validation_spec: InstanceDatasetSpec,
    image_id: int,
    pretrained_checkpoint: str | Path,
    work_dir: str | Path,
    device: int = 0,
    runtime: ValidationMemoryRuntime | None = None,
    checkpoint_verifier: CheckpointVerifier = verify_mit_b0_checkpoint_file,
) -> dict[str, object]:
    """Run the selected image through the real FP16 validation path."""

    if isinstance(device, bool) or device != 0:
        raise ValueError("the initial single-L4 validation device must be 0")
    resolved_runtime = runtime or _load_runtime()
    torch_module = resolved_runtime.torch
    if not torch_module.cuda.is_available():
        raise RuntimeError("CUDA is required for the validation-memory gate")

    official_config = resolved_runtime.load_config(OFFICIAL_MASK2FORMER_CONFIG)
    config, evidence = build_validation_memory_config(
        official_config,
        project_config,
        train_spec,
        validation_spec=validation_spec,
        image_id=image_id,
        pretrained_checkpoint=pretrained_checkpoint,
        work_dir=work_dir,
        checkpoint_verifier=checkpoint_verifier,
    )
    runner = resolved_runtime.build_runner(config)
    torch_module.cuda.init()
    device_object = torch_module.device(f"cuda:{device}")
    torch_module.cuda.reset_peak_memory_stats(device_object)
    metrics = runner.val()
    torch_module.cuda.synchronize(device_object)

    peak_bytes = torch_module.cuda.max_memory_allocated(device_object)
    properties = torch_module.cuda.get_device_properties(device_object)
    total_bytes = _positive_integer(
        getattr(properties, "total_memory", None),
        "CUDA total memory",
    )
    peak_vram_mib = round(peak_bytes / BYTES_PER_MIB, 2)
    total_vram_mib = round(total_bytes / BYTES_PER_MIB, 2)
    headroom_percent = round(
        max(total_bytes - peak_bytes, 0) / total_bytes * 100,
        2,
    )
    if headroom_percent < REQUIRED_VRAM_HEADROOM_PERCENT:
        raise RuntimeError(
            "validation completed without the required "
            f"{REQUIRED_VRAM_HEADROOM_PERCENT:.1f}% VRAM headroom: "
            f"observed {headroom_percent:.2f}%"
        )
    if not isinstance(metrics, Mapping):
        raise RuntimeError("validation runner did not return metric results")

    return {
        **evidence,
        "status": "pass",
        "gpu_name": str(getattr(properties, "name", "unknown")),
        "peak_vram_mib": peak_vram_mib,
        "total_vram_mib": total_vram_mib,
        "vram_headroom_percent": headroom_percent,
        "required_headroom_percent": REQUIRED_VRAM_HEADROOM_PERCENT,
        "metrics": _json_mapping(metrics),
    }


def _image_record(
    spec: InstanceDatasetSpec,
    *,
    image_id: int,
) -> tuple[int, int, int]:
    payload = json.loads(spec.annotation_path.read_text(encoding="utf-8"))
    images = _mapping(payload, "COCO annotation root").get("images")
    if not isinstance(images, list):
        raise ValueError("COCO images must be a list")
    for dataset_index, image in enumerate(images):
        if isinstance(image, Mapping) and image.get("id") == image_id:
            return (
                dataset_index,
                _positive_integer(image.get("width"), "image width"),
                _positive_integer(image.get("height"), "image height"),
            )
    raise ValueError(f"requested image_id {image_id} does not exist")


def _query_mask_gib(
    query_count: int,
    pixel_count: int,
    *,
    bytes_per_value: int,
) -> float:
    return round(query_count * pixel_count * bytes_per_value / BYTES_PER_GIB, 2)


def _json_mapping(value: Mapping[object, object]) -> dict[str, object]:
    try:
        payload = json.loads(json.dumps(dict(value)))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("validation metrics are not JSON serializable") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("validation metrics must serialize to a mapping")
    return payload


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _mutable_mapping(value: Any, name: str) -> Any:
    if not callable(getattr(value, "get", None)) or not hasattr(
        value,
        "__setitem__",
    ):
        raise ValueError(f"{name} must be a mutable mapping")
    return value


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _positive_integer(value: Any, name: str) -> int:
    return _integer(value, name, minimum=1)


def _load_runtime() -> ValidationMemoryRuntime:  # pragma: no cover
    import torch
    from mmengine.hub import get_config  # type: ignore[reportMissingImports]
    from mmengine.runner import Runner  # type: ignore[reportMissingImports]
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]

    register_all_modules(init_default_scope=True)
    importlib.import_module("src.models.mit_mask2former.backbone")
    return ValidationMemoryRuntime(
        torch=torch,
        load_config=get_config,
        build_runner=Runner.from_cfg,
    )
