"""Swappable COCO instance-dataset contract for MiT-Mask2Former."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import ROAD_DAMAGE_CLASSES


@dataclass(frozen=True)
class InstanceDatasetSpec:
    """Paths and class contract for one COCO instance-segmentation split."""

    name: str
    data_root: Path
    ann_file: str
    image_prefix: str
    classes: tuple[str, ...] = ROAD_DAMAGE_CLASSES

    def __post_init__(self) -> None:
        normalized_name = self.name.strip()
        if not normalized_name:
            raise ValueError("dataset name must not be empty")
        normalized_classes = tuple(self.classes)
        if not normalized_classes or any(
            not isinstance(name, str) or not name.strip()
            for name in normalized_classes
        ):
            raise ValueError("dataset classes must contain non-empty strings")
        normalized_classes = tuple(name.strip() for name in normalized_classes)
        if len(set(normalized_classes)) != len(normalized_classes):
            raise ValueError("dataset classes must be unique")
        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "data_root", Path(self.data_root))
        object.__setattr__(
            self,
            "ann_file",
            _validate_relative_path(self.ann_file, "annotation file"),
        )
        object.__setattr__(
            self,
            "image_prefix",
            _validate_relative_path(self.image_prefix, "image prefix"),
        )
        object.__setattr__(self, "classes", normalized_classes)

    @property
    def annotation_path(self) -> Path:
        return (self.data_root / self.ann_file).resolve()

    @property
    def image_root(self) -> Path:
        return (self.data_root / self.image_prefix).resolve()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "data_root": str(self.data_root.resolve()),
            "ann_file": self.ann_file,
            "image_prefix": self.image_prefix,
            "classes": list(self.classes),
        }


def build_dataset_config(
    spec: InstanceDatasetSpec,
    *,
    transformed: bool,
    image_size: int = 640,
    dataset_index: int | None = None,
) -> dict[str, object]:
    """Build a deterministic MMDetection dataset config for GT inspection."""

    _validate_image_size(image_size)
    if dataset_index is not None and (
        isinstance(dataset_index, bool)
        or not isinstance(dataset_index, int)
        or dataset_index < 0
    ):
        raise ValueError("dataset index must be a non-negative integer")
    base_pipeline: tuple[dict[str, object], ...] = (
        {"type": "LoadImageFromFile"},
        {
            "type": "LoadAnnotations",
            "with_bbox": True,
            "with_mask": True,
            "poly2mask": True,
        },
    )
    # Fixed-size padding belongs to the model data preprocessor. A pipeline
    # Pad would overwrite img_shape and make Mask2Former treat padded pixels as
    # image content when it builds its transformer padding mask.
    transform_pipeline: tuple[dict[str, object], ...] = (
        (
            {
                "type": "Resize",
                "scale": (image_size, image_size),
                "keep_ratio": True,
            },
        )
        if transformed
        else ()
    )
    pipeline = [*base_pipeline, *transform_pipeline, {"type": "PackDetInputs"}]
    config: dict[str, object] = {
        "type": "CocoDataset",
        "data_root": str(spec.data_root.resolve()),
        "ann_file": spec.ann_file,
        "data_prefix": {"img": f"{spec.image_prefix.rstrip('/')}/"},
        "metainfo": {"classes": spec.classes},
        "filter_cfg": {"filter_empty_gt": True, "min_size": 1},
        "test_mode": False,
        "pipeline": pipeline,
    }
    if dataset_index is not None:
        config["indices"] = [dataset_index]
    return config


def build_dataloader_config(dataset: object) -> dict[str, object]:
    """Build a one-sample, ordered MMEngine dataloader config."""

    return {
        "batch_size": 1,
        "num_workers": 0,
        "persistent_workers": False,
        "drop_last": False,
        "sampler": {"type": "DefaultSampler", "shuffle": False},
        "collate_fn": {"type": "pseudo_collate"},
        "dataset": dataset,
    }


def inspect_coco_dataset(
    spec: InstanceDatasetSpec,
    *,
    image_id: int | None = None,
) -> dict[str, object]:
    """Fail fast on structural drift before MMDetection loads the first sample."""

    annotation_path = spec.annotation_path
    if not annotation_path.is_file():
        raise FileNotFoundError(f"annotation file does not exist: {annotation_path}")
    try:
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"annotation file is not valid JSON: {annotation_path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("COCO annotation root must be a mapping")

    images = _mapping_list(payload, "images")
    annotations = _mapping_list(payload, "annotations")
    categories = _mapping_list(payload, "categories")
    if not images:
        raise ValueError("COCO dataset contains no images")
    if not annotations:
        raise ValueError("COCO dataset contains no annotations")

    category_ids = _unique_integer_field(categories, "id", "category")
    category_names = [
        _nonempty_string(category.get("name"), "category name")
        for category in categories
    ]
    if len(set(category_names)) != len(category_names):
        raise ValueError("COCO category names must be unique")
    if set(category_names) != set(spec.classes) or len(category_names) != len(
        spec.classes
    ):
        raise ValueError(
            "COCO category names do not match the configured class contract: "
            f"expected {list(spec.classes)}, observed {category_names}"
        )
    category_id_set = set(category_ids)
    category_ids_by_name = {
        name: category_id
        for name, category_id in zip(category_names, category_ids, strict=True)
    }

    image_ids = _unique_integer_field(images, "id", "image")
    images_by_id = dict(zip(image_ids, images, strict=True))
    _unique_integer_field(annotations, "id", "annotation")
    instance_counts: Counter[int] = Counter()
    framework_annotated_image_ids: set[int] = set()
    for annotation in annotations:
        annotation_image_id = _integer(
            annotation.get("image_id"),
            "annotation image_id",
        )
        category_id = _integer(
            annotation.get("category_id"),
            "annotation category_id",
        )
        if annotation_image_id not in images_by_id:
            raise ValueError(
                f"annotation references unknown image_id {annotation_image_id}"
            )
        if category_id not in category_id_set:
            raise ValueError(f"annotation references unknown category_id {category_id}")
        framework_annotated_image_ids.add(annotation_image_id)
        _validate_bbox(annotation.get("bbox"))
        _positive_number(annotation.get("area"), "annotation area")
        _validate_segmentation(annotation.get("segmentation"))
        iscrowd = annotation.get("iscrowd", 0)
        if iscrowd not in (0, 1, False, True):
            raise ValueError("annotation iscrowd must be 0 or 1")
        if not bool(iscrowd):
            instance_counts[annotation_image_id] += 1

    annotated_images = [
        image
        for image in images
        if instance_counts[_integer(image["id"], "image id")]
    ]
    if not annotated_images:
        raise ValueError("COCO dataset has no non-crowd annotated image")
    framework_filtered_images = [
        image
        for image in images
        if _integer(image.get("id"), "image id") in framework_annotated_image_ids
        and min(
            _positive_integer(image.get("width"), "image width"),
            _positive_integer(image.get("height"), "image height"),
        )
        >= 1
    ]
    if image_id is None:
        selected_image = annotated_images[0]
    else:
        requested_image_id = _integer(image_id, "requested image_id")
        if requested_image_id not in images_by_id:
            raise ValueError(
                f"requested image_id {requested_image_id} does not exist"
            )
        if not instance_counts[requested_image_id]:
            raise ValueError(
                f"requested image_id {requested_image_id} has no non-crowd "
                "instances to render"
            )
        selected_image = images_by_id[requested_image_id]
    selected_image_id = _integer(selected_image.get("id"), "image id")
    selected_dataset_index = next(
        index
        for index, framework_image in enumerate(framework_filtered_images)
        if _integer(framework_image.get("id"), "image id") == selected_image_id
    )
    _positive_integer(selected_image.get("width"), "image width")
    _positive_integer(selected_image.get("height"), "image height")
    file_name = _validate_relative_path(
        _nonempty_string(selected_image.get("file_name"), "image file_name"),
        "image file_name",
    )
    selected_image_path = (spec.image_root / file_name).resolve()
    if not selected_image_path.is_relative_to(spec.image_root):
        raise ValueError("selected image path escapes the configured image prefix")
    if not selected_image_path.is_file():
        raise FileNotFoundError(
            f"selected image does not exist: {selected_image_path}"
        )

    return {
        "annotation_path": str(annotation_path),
        "annotation_sha256": _sha256_file(annotation_path),
        "images": len(images),
        "annotations": len(annotations),
        "classes": list(spec.classes),
        "category_ids_by_class": {
            name: category_ids_by_name[name] for name in spec.classes
        },
        "max_instances_per_image": max(instance_counts.values()),
        "image_file_check_scope": "selected_image_only",
        "verified_image_files": 1,
        "selected_image_id": selected_image_id,
        "selected_dataset_index": selected_dataset_index,
        "selected_image_path": str(selected_image_path),
        "selected_instances": instance_counts[selected_image_id],
    }


def _mapping_list(payload: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    value = payload.get(key)
    if not isinstance(value, list) or not all(
        isinstance(item, Mapping) for item in value
    ):
        raise ValueError(f"COCO {key} must be a list of mappings")
    return value


def _unique_integer_field(
    items: Sequence[Mapping[str, Any]],
    field: str,
    label: str,
) -> list[int]:
    values = [_integer(item.get(field), f"{label} {field}") for item in items]
    if len(set(values)) != len(values):
        raise ValueError(f"COCO {label} {field} values must be unique")
    return values


def _validate_bbox(value: Any) -> None:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("annotation bbox must contain [x, y, width, height]")
    numbers = [_finite_number(item, "annotation bbox coordinate") for item in value]
    if numbers[2] <= 0 or numbers[3] <= 0:
        raise ValueError("annotation bbox width and height must be positive")


def _validate_segmentation(value: Any) -> None:
    if isinstance(value, list):
        if not value:
            raise ValueError("annotation polygon segmentation must not be empty")
        for polygon in value:
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                raise ValueError(
                    "annotation polygon must contain at least three coordinate pairs"
                )
            for coordinate in polygon:
                _finite_number(coordinate, "annotation polygon coordinate")
        return
    if isinstance(value, Mapping):
        size = value.get("size")
        counts = value.get("counts")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(not isinstance(item, int) or item <= 0 for item in size)
            or not isinstance(counts, (str, list))
            or not counts
        ):
            raise ValueError("annotation RLE segmentation is malformed")
        return
    raise ValueError("annotation segmentation must be polygon or RLE data")


def _validate_image_size(image_size: int) -> None:
    if image_size < 64 or image_size % 32:
        raise ValueError("image size must be at least 64 and divisible by 32")


def _validate_relative_path(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must not be empty")
    path = Path(value.strip())
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be a relative path inside data_root")
    normalized = path.as_posix().strip("/")
    if not normalized or normalized == ".":
        raise ValueError(f"{label} must identify a path inside data_root")
    return normalized


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _positive_integer(value: Any, label: str) -> int:
    result = _integer(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive_number(value: Any, label: str) -> float:
    result = _finite_number(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
