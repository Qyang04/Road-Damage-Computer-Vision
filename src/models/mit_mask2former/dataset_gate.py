"""Load and render one real COCO batch before MiT-Mask2Former training."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Any

from .dataset import (
    InstanceDatasetSpec,
    build_dataloader_config,
    build_dataset_config,
    inspect_coco_dataset,
)


SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class DatasetPreviewRuntime:
    """Injectable MMDetection boundary used by the preview gate."""

    register_modules: Callable[[], None]
    build_dataset: Callable[[dict[str, object]], Any]
    build_dataloader: Callable[[dict[str, object]], Iterable[Mapping[str, Any]]]
    render_sample: Callable[[Any, Any, Mapping[str, Any], Path], None]


def run_dataset_preview(
    spec: InstanceDatasetSpec,
    *,
    output_dir: str | Path = "outputs/mit_mask2former_dataset_review",
    image_size: int = 640,
    image_id: int | None = None,
    runtime: DatasetPreviewRuntime | None = None,
) -> dict[str, object]:
    """Validate, load, and render one original/transformed GT sample."""

    dataset_evidence = inspect_coco_dataset(spec, image_id=image_id)
    selected_dataset_index = dataset_evidence["selected_dataset_index"]
    if isinstance(selected_dataset_index, bool) or not isinstance(
        selected_dataset_index,
        int,
    ):
        raise RuntimeError("selected dataset index must be an integer")
    resolved_runtime = runtime or _load_runtime()
    resolved_runtime.register_modules()

    original = _load_sample(
        resolved_runtime,
        spec,
        transformed=False,
        image_size=image_size,
        dataset_index=selected_dataset_index,
    )
    transformed = _load_sample(
        resolved_runtime,
        spec,
        transformed=True,
        image_size=image_size,
        dataset_index=selected_dataset_index,
    )
    expected_image_id = dataset_evidence["selected_image_id"]
    if (
        original.summary["image_id"] != transformed.summary["image_id"]
        or original.summary["image_id"] != expected_image_id
    ):
        raise RuntimeError(
            "original and transformed pipelines did not load the same image"
        )
    if original.summary["labels"] != transformed.summary["labels"]:
        raise RuntimeError("transformation changed the ground-truth class labels")
    if original.summary["instances"] != transformed.summary["instances"]:
        raise RuntimeError("transformation changed the ground-truth instance count")
    _validate_resized_sample(transformed.summary, image_size)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    original_path = destination / "original_gt.png"
    transformed_path = destination / "transformed_gt.png"
    resolved_runtime.render_sample(
        original.input_tensor,
        original.data_sample,
        original.dataset_meta,
        original_path,
    )
    resolved_runtime.render_sample(
        transformed.input_tensor,
        transformed.data_sample,
        transformed.dataset_meta,
        transformed_path,
    )
    for rendered_path in (original_path, transformed_path):
        if not rendered_path.is_file() or rendered_path.stat().st_size == 0:
            raise RuntimeError(f"GT preview was not written: {rendered_path}")

    report_path = destination / "report.json"
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "engineering_only": True,
        "prediction_visualization": False,
        "dataset_spec": spec.as_dict(),
        "dataset": dataset_evidence,
        "original": original.summary,
        "transformed": transformed.summary,
        "outputs": {
            "original_gt": str(original_path.resolve()),
            "transformed_gt": str(transformed_path.resolve()),
            "report": str(report_path.resolve()),
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


@dataclass(frozen=True)
class _LoadedSample:
    input_tensor: Any
    data_sample: Any
    dataset_meta: Mapping[str, Any]
    summary: dict[str, object]


def _load_sample(
    runtime: DatasetPreviewRuntime,
    spec: InstanceDatasetSpec,
    *,
    transformed: bool,
    image_size: int,
    dataset_index: int,
) -> _LoadedSample:
    dataset_config = build_dataset_config(
        spec,
        transformed=transformed,
        image_size=image_size,
        dataset_index=dataset_index,
    )
    dataset = runtime.build_dataset(dataset_config)
    dataset_meta = getattr(dataset, "metainfo", None)
    if not isinstance(dataset_meta, Mapping):
        raise RuntimeError("built dataset does not expose MMDetection metainfo")
    dataloader = runtime.build_dataloader(build_dataloader_config(dataset))
    try:
        batch = next(iter(dataloader))
    except StopIteration as exc:
        raise RuntimeError("dataset produced no loadable annotated batch") from exc
    if not isinstance(batch, Mapping):
        raise RuntimeError("dataloader batch must be a mapping")
    input_tensor = _single_item(batch.get("inputs"), "inputs")
    data_sample = _single_item(batch.get("data_samples"), "data_samples")
    return _LoadedSample(
        input_tensor=input_tensor,
        data_sample=data_sample,
        dataset_meta=dataset_meta,
        summary=_summarize_sample(input_tensor, data_sample),
    )


def _single_item(value: Any, label: str) -> Any:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RuntimeError(f"batch {label} must be a one-item sequence")
    if len(value) != 1:
        raise RuntimeError(f"batch {label} must contain exactly one item")
    return value[0]


def _summarize_sample(input_tensor: Any, data_sample: Any) -> dict[str, object]:
    shape = getattr(input_tensor, "shape", None)
    if shape is None or len(shape) != 3:
        raise RuntimeError("packed input must be a CHW tensor")
    metainfo = getattr(data_sample, "metainfo", None)
    if not isinstance(metainfo, Mapping):
        raise RuntimeError("data sample does not expose metainfo")
    instances = getattr(data_sample, "gt_instances", None)
    if instances is None:
        raise RuntimeError("data sample does not contain gt_instances")
    labels = _tensor_list(getattr(instances, "labels", None), "labels")
    masks = getattr(instances, "masks", None)
    if masks is None or not callable(getattr(masks, "to_ndarray", None)):
        raise RuntimeError("ground-truth instances do not contain decodable masks")
    mask_array = masks.to_ndarray()
    if getattr(mask_array, "ndim", None) != 3:
        raise RuntimeError("ground-truth masks must have shape [N, H, W]")
    if int(mask_array.shape[0]) != len(labels) or not labels:
        raise RuntimeError("ground-truth labels and masks are empty or misaligned")
    mask_areas = [int(value) for value in mask_array.sum(axis=(1, 2)).tolist()]
    if any(area <= 0 for area in mask_areas):
        raise RuntimeError("ground-truth masks must have positive pixel area")
    image_id = metainfo.get("img_id")
    if isinstance(image_id, bool) or not isinstance(image_id, int):
        raise RuntimeError("data sample img_id must be an integer")
    return {
        "image_id": image_id,
        "image_path": str(metainfo.get("img_path", "")),
        "input_shape": [int(dimension) for dimension in shape],
        "original_shape": _shape_list(metainfo.get("ori_shape"), "ori_shape"),
        "image_shape": _shape_list(metainfo.get("img_shape"), "img_shape"),
        "instances": len(labels),
        "labels": labels,
        "mask_areas": mask_areas,
    }


def _tensor_list(value: Any, label: str) -> list[int]:
    if value is None:
        raise RuntimeError(f"ground-truth instances do not contain {label}")
    try:
        result = value.detach().cpu().tolist()
    except AttributeError as exc:
        raise RuntimeError(f"ground-truth {label} must be a tensor") from exc
    if not isinstance(result, list):
        raise RuntimeError(f"ground-truth {label} must be one-dimensional")
    return [int(item) for item in result]


def _shape_list(value: Any, label: str) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RuntimeError(f"data sample {label} must be a shape sequence")
    if len(value) < 2:
        raise RuntimeError(f"data sample {label} must contain height and width")
    return [int(value[0]), int(value[1])]


def _validate_resized_sample(
    summary: Mapping[str, object],
    image_size: int,
) -> None:
    """Require aspect-ratio resize while deferring padding to the model."""

    input_shape = summary.get("input_shape")
    image_shape = summary.get("image_shape")
    if (
        not isinstance(input_shape, Sequence)
        or isinstance(input_shape, (str, bytes))
        or len(input_shape) != 3
    ):
        raise RuntimeError("transformed input shape must be CHW")
    resized_shape = [int(input_shape[1]), int(input_shape[2])]
    if (
        any(dimension <= 0 or dimension > image_size for dimension in resized_shape)
        or max(resized_shape) != image_size
    ):
        raise RuntimeError(
            "transformed input must preserve aspect ratio within the configured "
            "image size"
        )
    if image_shape != resized_shape:
        raise RuntimeError(
            "transformed img_shape must describe unpadded image content"
        )


def _prepare_visualization_sample(
    data_sample: Any,
    convert_box_types: Callable[[list[Any]], Sequence[Any] | None],
) -> Any:
    """Copy a sample to CPU and apply MMDetection's box-to-tensor adapter."""

    cpu_method = getattr(data_sample, "cpu", None)
    if not callable(cpu_method):
        raise RuntimeError("data sample does not support CPU visualization")
    cpu_sample = cpu_method()
    samples = [cpu_sample]
    converted_samples = convert_box_types(samples)
    if converted_samples is None:
        return samples[0]
    if not isinstance(converted_samples, Sequence) or len(converted_samples) != 1:
        raise RuntimeError("box-type conversion did not return one data sample")
    return converted_samples[0]


def _load_runtime() -> DatasetPreviewRuntime:  # pragma: no cover - OpenMMLab adapter
    from mmengine.runner import Runner  # type: ignore[reportMissingImports]
    from mmdet.models.utils import (  # type: ignore[reportMissingImports]
        samplelist_boxtype2tensor,
    )
    from mmdet.registry import DATASETS  # type: ignore[reportMissingImports]
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]
    from mmdet.visualization import (  # type: ignore[reportMissingImports]
        DetLocalVisualizer,
    )

    def register_modules() -> None:
        register_all_modules(init_default_scope=True)
        importlib.import_module("src.models.mit_mask2former.backbone")

    def render_sample(
        input_tensor: Any,
        data_sample: Any,
        dataset_meta: Mapping[str, Any],
        output_path: Path,
    ) -> None:
        image = input_tensor.detach().cpu().permute(1, 2, 0).numpy()
        image = image.clip(0, 255).astype("uint8", copy=False)
        if image.shape[2] == 1:
            image = image.repeat(3, axis=2)
        image = image[:, :, ::-1].copy()
        cpu_sample = _prepare_visualization_sample(
            data_sample,
            samplelist_boxtype2tensor,
        )
        visualizer = DetLocalVisualizer(name=f"gt-preview-{output_path.stem}")
        visualizer.dataset_meta = dict(dataset_meta)
        visualizer.add_datasample(
            output_path.stem,
            image,
            data_sample=cpu_sample,
            draw_gt=True,
            draw_pred=False,
            show=False,
            wait_time=0,
            out_file=str(output_path),
        )

    return DatasetPreviewRuntime(
        register_modules=register_modules,
        build_dataset=DATASETS.build,
        build_dataloader=Runner.build_dataloader,
        render_sample=render_sample,
    )


__all__ = [
    "DatasetPreviewRuntime",
    "InstanceDatasetSpec",
    "build_dataloader_config",
    "build_dataset_config",
    "inspect_coco_dataset",
    "run_dataset_preview",
]
