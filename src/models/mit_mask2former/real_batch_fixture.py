"""Real-CP1 loss/backward gate for the plain MiT-B0 Mask2Former."""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .config import prepare_mit_b0_mask2former_config
from .contracts import MASK2FORMER_NUM_QUERIES
from .dataset import (
    InstanceDatasetSpec,
    build_dataloader_config,
    build_dataset_config,
    inspect_coco_dataset,
)
from .official_fixture import OFFICIAL_MASK2FORMER_CONFIG


SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class RealBatchRuntime:
    """Injectable OpenMMLab boundary for the real-batch engineering gate."""

    torch: Any
    register_modules: Callable[[], None]
    load_config: Callable[[str], Any]
    build_model: Callable[[MutableMapping[str, Any]], Any]
    build_dataset: Callable[[dict[str, object]], Any]
    build_dataloader: Callable[[dict[str, object]], Iterable[Mapping[str, Any]]]


def run_real_batch_fixture(
    spec: InstanceDatasetSpec,
    *,
    runtime: RealBatchRuntime | None = None,
    device: str = "cuda:0",
    image_size: int = 640,
) -> dict[str, object]:
    """Run one real annotated batch through loss and backward without updating."""

    if image_size < 64 or image_size % 32:
        raise ValueError("image size must be at least 64 and divisible by 32")
    resolved_runtime = runtime or _load_runtime()
    torch_module = resolved_runtime.torch
    is_cuda = device.casefold().startswith("cuda")
    device_object = torch_module.device(device)
    if is_cuda and not torch_module.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    dataset_evidence = inspect_coco_dataset(spec)
    max_instances_value = dataset_evidence["max_instances_per_image"]
    if isinstance(max_instances_value, bool) or not isinstance(
        max_instances_value, int
    ):
        raise RuntimeError("dataset maximum-instance evidence must be an integer")
    max_instances = max_instances_value
    if max_instances >= MASK2FORMER_NUM_QUERIES:
        raise RuntimeError(
            "dataset maximum instances must remain below the query capacity"
        )

    resolved_runtime.register_modules()
    config = resolved_runtime.load_config(OFFICIAL_MASK2FORMER_CONFIG)
    model_config, architecture = prepare_mit_b0_mask2former_config(
        config,
        training_image_size=image_size,
        num_things_classes=len(spec.classes),
    )
    config_source = _config_source_path(config)
    fixed_size = _batch_fixed_size(model_config)
    if fixed_size != (image_size, image_size):
        raise RuntimeError("model batch padding does not match the requested image size")

    dataset_config = build_dataset_config(
        spec,
        transformed=True,
        image_size=image_size,
    )
    dataset = resolved_runtime.build_dataset(dataset_config)
    dataloader = resolved_runtime.build_dataloader(build_dataloader_config(dataset))
    batch = _first_batch(dataloader)
    raw_summary = _summarize_raw_batch(torch_module, batch)
    if raw_summary["image_id"] != dataset_evidence["selected_image_id"]:
        raise RuntimeError("dataloader did not return the selected COCO image")

    torch_module.manual_seed(42)
    if is_cuda:
        torch_module.cuda.init()
        torch_module.cuda.manual_seed_all(42)
        torch_module.cuda.reset_peak_memory_stats(device_object)

    model = resolved_runtime.build_model(model_config)
    model.init_weights()
    model.to(device=device_object)
    model.train()

    processed = model.data_preprocessor(batch, training=True)
    if not isinstance(processed, Mapping):
        raise RuntimeError("model data preprocessor must return a mapping")
    processed_inputs = cast(Any, processed.get("inputs"))
    if not torch_module.is_tensor(processed_inputs):
        raise RuntimeError("processed model inputs must be a tensor")
    processed_shape = [int(value) for value in processed_inputs.shape]
    expected_shape = [1, 3, image_size, image_size]
    if processed_shape != expected_shape:
        raise RuntimeError(
            f"processed input shape must be {expected_shape}; observed {processed_shape}"
        )
    processed_samples = processed.get("data_samples")
    if not isinstance(processed_samples, Sequence) or len(processed_samples) != 1:
        raise RuntimeError("processed batch must contain exactly one data sample")
    processed_targets = _summarize_targets(processed_samples[0])
    if processed_targets["image_id"] != raw_summary["image_id"]:
        raise RuntimeError("data preprocessing changed the selected image ID")
    if processed_targets["labels"] != raw_summary["labels"]:
        raise RuntimeError("data preprocessing changed ground-truth labels")
    if processed_targets["mask_areas"] != raw_summary["mask_areas"]:
        raise RuntimeError("data preprocessing changed ground-truth mask areas")

    losses = model.loss(processed_inputs, list(processed_samples))
    if not isinstance(losses, Mapping):
        raise RuntimeError("MiT-B0 Mask2Former loss output must be a mapping")
    named_losses = _named_loss_tensors(torch_module, losses)
    if not named_losses:
        raise RuntimeError("MiT-B0 Mask2Former returned no real-batch loss tensors")
    if not all(_is_finite(torch_module, loss) for loss in named_losses.values()):
        raise RuntimeError("MiT-B0 Mask2Former returned a non-finite loss")
    mean_losses = [loss.mean() for loss in named_losses.values()]
    total_loss = mean_losses[0]
    for mean_loss in mean_losses[1:]:
        total_loss = total_loss + mean_loss
    total_loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    finite_gradients = bool(gradients) and all(
        _is_finite(torch_module, gradient) for gradient in gradients
    )
    if not finite_gradients:
        raise RuntimeError("MiT-B0 Mask2Former produced invalid real-batch gradients")
    gradient_groups = {
        "backbone": _finite_gradient_count(
            torch_module,
            model.backbone.parameters(),
            "backbone",
        ),
        "panoptic_head": _finite_gradient_count(
            torch_module,
            model.panoptic_head.parameters(),
            "panoptic head",
        ),
    }

    if is_cuda:
        torch_module.cuda.synchronize(device_object)
        peak_vram_mib: float | None = round(
            torch_module.cuda.max_memory_allocated(device_object) / (1024**2),
            2,
        )
    else:
        peak_vram_mib = None

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "engineering_only": True,
        "optimizer_created": False,
        "optimizer_step": False,
        "dataset": dataset_evidence,
        "config": {
            "reference": OFFICIAL_MASK2FORMER_CONFIG,
            "source": str(config_source),
            "source_sha256": _sha256_file(config_source),
            "model_config_sha256": hashlib.sha256(
                repr(model_config).encode("utf-8")
            ).hexdigest(),
            "training_image_size": list(fixed_size),
            "architecture": architecture,
        },
        "batch": {
            "image_id": raw_summary["image_id"],
            "raw_input_shape": raw_summary["raw_input_shape"],
            "processed_input_shape": processed_shape,
            "processed_mask_shape": processed_targets["mask_shape"],
            "instances": raw_summary["instances"],
            "labels": raw_summary["labels"],
            "mask_areas": raw_summary["mask_areas"],
            "training_preprocessor": True,
        },
        "losses": {
            name: float(loss.detach().mean().item())
            for name, loss in named_losses.items()
        },
        "total_loss": float(total_loss.detach().item()),
        "finite_gradients": finite_gradients,
        "gradient_tensors": len(gradients),
        "gradient_groups": gradient_groups,
        "peak_vram_mib": peak_vram_mib,
    }


def _first_batch(
    dataloader: Iterable[Mapping[str, Any]],
) -> Mapping[str, Any]:
    try:
        batch = next(iter(dataloader))
    except StopIteration as exc:
        raise RuntimeError("dataset produced no annotated real batch") from exc
    if not isinstance(batch, Mapping):
        raise RuntimeError("dataloader batch must be a mapping")
    return batch


def _summarize_raw_batch(
    torch_module: Any,
    batch: Mapping[str, Any],
) -> dict[str, object]:
    inputs = batch.get("inputs")
    samples = batch.get("data_samples")
    if not isinstance(inputs, Sequence) or len(inputs) != 1:
        raise RuntimeError("raw batch must contain exactly one input")
    if not torch_module.is_tensor(inputs[0]) or len(inputs[0].shape) != 3:
        raise RuntimeError("raw batch input must be a CHW tensor")
    if not isinstance(samples, Sequence) or len(samples) != 1:
        raise RuntimeError("raw batch must contain exactly one data sample")
    targets = _summarize_targets(samples[0])
    return {
        **targets,
        "raw_input_shape": [int(value) for value in inputs[0].shape],
    }


def _summarize_targets(data_sample: Any) -> dict[str, object]:
    metainfo = getattr(data_sample, "metainfo", None)
    if not isinstance(metainfo, Mapping):
        raise RuntimeError("data sample does not expose metainfo")
    image_id = metainfo.get("img_id")
    if isinstance(image_id, bool) or not isinstance(image_id, int):
        raise RuntimeError("data sample img_id must be an integer")
    instances = getattr(data_sample, "gt_instances", None)
    if instances is None:
        raise RuntimeError("data sample does not contain ground-truth instances")
    labels_value: Any = getattr(instances, "labels", None)
    try:
        labels = [int(value) for value in labels_value.detach().cpu().tolist()]
    except AttributeError as exc:
        raise RuntimeError("ground-truth labels must be a tensor") from exc
    masks = getattr(instances, "masks", None)
    if masks is None or not callable(getattr(masks, "to_ndarray", None)):
        raise RuntimeError("ground-truth masks must be decodable")
    mask_array = masks.to_ndarray()
    if getattr(mask_array, "ndim", None) != 3 or mask_array.shape[0] != len(labels):
        raise RuntimeError("ground-truth masks and labels are misaligned")
    mask_areas = [int(value) for value in mask_array.sum(axis=(1, 2)).tolist()]
    if not labels or any(area <= 0 for area in mask_areas):
        raise RuntimeError("ground-truth masks must be non-empty")
    return {
        "image_id": image_id,
        "instances": len(labels),
        "labels": labels,
        "mask_areas": mask_areas,
        "mask_shape": [int(value) for value in mask_array.shape],
    }


def _batch_fixed_size(model_config: Mapping[str, Any]) -> tuple[int, int]:
    preprocessor = model_config.get("data_preprocessor")
    if not isinstance(preprocessor, Mapping):
        raise RuntimeError("model data preprocessor config is missing")
    augments = preprocessor.get("batch_augments")
    if not isinstance(augments, Sequence) or len(augments) != 1:
        raise RuntimeError("model batch augment config is missing")
    augment = augments[0]
    if not isinstance(augment, Mapping):
        raise RuntimeError("model batch padding config is malformed")
    size = augment.get("size")
    if not isinstance(size, Sequence) or len(size) != 2:
        raise RuntimeError("model batch padding size is malformed")
    return int(size[0]), int(size[1])


def _named_loss_tensors(
    torch_module: Any,
    losses: Mapping[str, Any],
) -> dict[str, Any]:
    named: dict[str, Any] = {}

    def collect(name: str, value: Any) -> None:
        if torch_module.is_tensor(value):
            named[name] = value
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, item in enumerate(value):
                collect(f"{name}[{index}]", item)

    for loss_name, loss_value in losses.items():
        if "loss" in loss_name.casefold():
            collect(loss_name, loss_value)
    return named


def _finite_gradient_count(
    torch_module: Any,
    parameters: Any,
    group_name: str,
) -> int:
    gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients or not all(
        _is_finite(torch_module, gradient) for gradient in gradients
    ):
        raise RuntimeError(f"MiT-B0 Mask2Former {group_name} gradients are invalid")
    return len(gradients)


def _config_source_path(config: Any) -> Path:
    filename = getattr(config, "filename", None)
    if not filename:
        raise ValueError("resolved official config does not expose its source filename")
    path = Path(str(filename)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"official config source does not exist: {path}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite(torch_module: Any, tensor: Any) -> bool:
    return bool(torch_module.isfinite(tensor).all().item())


def _load_runtime() -> RealBatchRuntime:  # pragma: no cover - OpenMMLab adapter
    import torch
    from mmengine.hub import get_config  # type: ignore[reportMissingImports]
    from mmengine.runner import Runner  # type: ignore[reportMissingImports]
    from mmdet.registry import (  # type: ignore[reportMissingImports]
        DATASETS,
        MODELS,
    )
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]

    def register_modules() -> None:
        register_all_modules(init_default_scope=True)
        importlib.import_module("src.models.mit_mask2former.backbone")

    return RealBatchRuntime(
        torch=torch,
        register_modules=register_modules,
        load_config=get_config,
        build_model=MODELS.build,
        build_dataset=DATASETS.build,
        build_dataloader=Runner.build_dataloader,
    )
