"""Deterministic engineering-only COCO subset for Mask2Former overfit proof."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import ROAD_DAMAGE_CLASSES


MIN_OVERFIT_IMAGES = 20
MAX_OVERFIT_IMAGES = 50
DEFAULT_OVERFIT_IMAGES = 20
DEFAULT_OVERFIT_SEED = 42
TARGET_NEGATIVE_IMAGES = 2
SELECTION_POLICY = "class_balanced_low_density"


def create_overfit_subset(
    source_annotations: str | Path,
    output_annotations: str | Path,
    manifest_path: str | Path,
    *,
    subset_size: int = DEFAULT_OVERFIT_IMAGES,
    seed: int = DEFAULT_OVERFIT_SEED,
    classes: Sequence[str] = ROAD_DAMAGE_CLASSES,
) -> dict[str, Any]:
    """Select a stable, diverse CP1 subset and write COCO plus audit manifest."""

    if isinstance(subset_size, bool) or not MIN_OVERFIT_IMAGES <= subset_size <= MAX_OVERFIT_IMAGES:
        raise ValueError(
            f"overfit subset size must be between {MIN_OVERFIT_IMAGES} and "
            f"{MAX_OVERFIT_IMAGES}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("overfit subset seed must be an integer")
    class_names = _validated_class_names(classes)

    source_path = Path(source_annotations).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"source COCO annotations not found: {source_path}")
    output_path = Path(output_annotations).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    if output_path == source_path:
        raise ValueError("output annotations must differ from the source annotations")
    if manifest in {source_path, output_path}:
        raise ValueError("manifest path must differ from annotation paths")
    payload = _load_coco(source_path)
    images = _unique_records(payload, "images", "image")
    annotations = _unique_records(payload, "annotations", "annotation")
    categories = _validated_categories(payload, class_names)
    if len(images) < subset_size:
        raise ValueError(
            f"source COCO contains fewer images ({len(images)}) than the requested "
            f"overfit subset ({subset_size})"
        )

    images_by_id = {_integer(image.get("id"), "image id"): image for image in images}
    category_names = {
        _integer(category.get("id"), "category id"): str(category["name"])
        for category in categories
    }
    annotations_by_image: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        image_id = _integer(annotation.get("image_id"), "annotation image_id")
        category_id = _integer(
            annotation.get("category_id"),
            "annotation category_id",
        )
        if image_id not in images_by_id:
            raise ValueError(f"annotation references unknown image_id {image_id}")
        if category_id not in category_names:
            raise ValueError(f"annotation references unknown category_id {category_id}")
        annotations_by_image[image_id].append(annotation)

    noncrowd_by_image = {
        image_id: [
            annotation
            for annotation in annotations_by_image.get(image_id, [])
            if not bool(annotation.get("iscrowd", 0))
        ]
        for image_id in images_by_id
    }
    positive_ids = sorted(
        image_id for image_id, items in noncrowd_by_image.items() if items
    )
    negative_ids = sorted(
        image_id for image_id, items in noncrowd_by_image.items() if not items
    )
    negative_target = min(TARGET_NEGATIVE_IMAGES, len(negative_ids), subset_size)
    positive_target = subset_size - negative_target
    if len(positive_ids) < positive_target:
        negative_target = subset_size - len(positive_ids)
        positive_target = len(positive_ids)
    if len(negative_ids) < negative_target:
        raise ValueError("source COCO does not contain enough images for the subset")

    image_classes = {
        image_id: {
            category_names[_integer(annotation["category_id"], "category id")]
            for annotation in items
        }
        for image_id, items in noncrowd_by_image.items()
    }
    class_image_support = Counter(
        class_name
        for image_id in positive_ids
        for class_name in image_classes[image_id]
    )
    if positive_target < len(class_names):
        raise ValueError(
            "positive overfit subset must have room for every configured class"
        )
    minimum_images_per_class = min(
        2,
        positive_target // len(class_names),
    )
    _validate_class_image_support(
        class_names,
        class_image_support,
        minimum_images_per_class=minimum_images_per_class,
    )

    selected: set[int] = set()
    reasons: dict[int, set[str]] = defaultdict(set)
    class_order = sorted(
        class_names,
        key=lambda name: (class_image_support[name], class_names.index(name)),
    )
    class_image_targets = _balanced_class_image_targets(
        positive_target,
        class_order,
        class_image_support,
    )
    selected_class_images = _select_balanced_positive_images(
        positive_ids,
        noncrowd_by_image,
        image_classes,
        selected,
        reasons,
        positive_target,
        seed,
        class_order=class_order,
        class_image_targets=class_image_targets,
    )
    if any(
        selected_class_images[class_name] < class_image_targets[class_name]
        for class_name in class_names
    ):
        raise RuntimeError("overfit selector could not satisfy class-image targets")

    chosen_negatives = sorted(
        negative_ids,
        key=lambda item: (_stable_rank(seed, item), item),
    )[:negative_target]
    for image_id in chosen_negatives:
        selected.add(image_id)
        reasons[image_id].add("negative")
    if len(selected) != subset_size:
        raise RuntimeError(
            f"overfit selector produced {len(selected)} images; expected {subset_size}"
        )

    selected_ids = sorted(selected)
    selected_annotations = sorted(
        (
            dict(annotation)
            for annotation in annotations
            if _integer(annotation.get("image_id"), "annotation image_id") in selected
        ),
        key=lambda annotation: _integer(annotation.get("id"), "annotation id"),
    )
    subset_payload: dict[str, Any] = {
        "images": [dict(images_by_id[image_id]) for image_id in selected_ids],
        "annotations": selected_annotations,
        "categories": [dict(category) for category in categories],
    }
    for optional_key in ("info", "licenses"):
        if optional_key in payload:
            subset_payload[optional_key] = payload[optional_key]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(subset_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    selected_noncrowd = [
        annotation
        for image_id in selected_ids
        for annotation in noncrowd_by_image[image_id]
    ]
    selected_class_counts = Counter(
        category_names[_integer(annotation["category_id"], "category id")]
        for annotation in selected_noncrowd
    )
    selected_positive_ids = [
        image_id for image_id in selected_ids if noncrowd_by_image[image_id]
    ]
    selected_class_images = Counter(
        class_name
        for image_id in selected_positive_ids
        for class_name in image_classes[image_id]
    )
    selected_instance_counts = {
        str(image_id): len(noncrowd_by_image[image_id])
        for image_id in selected_positive_ids
    }
    report: dict[str, Any] = {
        "schema_version": "1.1",
        "status": "pass",
        "engineering_only": True,
        "selection_policy": SELECTION_POLICY,
        "source_annotations": str(source_path),
        "source_annotation_sha256": _sha256_file(source_path),
        "subset_annotations": str(output_path),
        "subset_annotation_sha256": _sha256_file(output_path),
        "seed": seed,
        "subset_size": subset_size,
        "source_images": len(images),
        "source_annotations_count": len(annotations),
        "selected_image_ids": selected_ids,
        "selected_annotation_ids": [
            _integer(annotation["id"], "annotation id")
            for annotation in selected_annotations
        ],
        "selected_positive_images": len(selected_positive_ids),
        "selected_negative_images": len(chosen_negatives),
        "available_negative_images": len(negative_ids),
        "selected_exact_rectangle_images": sum(
            _has_exact_rectangle(noncrowd_by_image[image_id])
            for image_id in selected_positive_ids
        ),
        "selected_irregular_images": sum(
            _has_irregular_mask(noncrowd_by_image[image_id])
            for image_id in selected_positive_ids
        ),
        "available_irregular_images": sum(
            _has_irregular_mask(noncrowd_by_image[image_id])
            for image_id in positive_ids
        ),
        "minimum_images_per_class": minimum_images_per_class,
        "source_category_images": {
            name: class_image_support[name] for name in class_names
        },
        "class_image_targets": {
            name: class_image_targets[name] for name in class_names
        },
        "category_images": {
            name: selected_class_images[name] for name in class_names
        },
        "category_instances": {
            name: selected_class_counts[name] for name in class_names
        },
        "max_instances_per_image": max(
            selected_instance_counts.values(),
            default=0,
        ),
        "selected_instance_counts_by_image": selected_instance_counts,
        "class_balance_passed": all(
            selected_class_images[name] >= class_image_targets[name]
            for name in class_names
        ),
        "selection_reasons_by_image": {
            str(image_id): sorted(reasons[image_id]) for image_id in selected_ids
        },
        "known_limitation": (
            "This subset is engineering-only; full scientific use requires the "
            "dataset quality gate and frozen split manifest to pass separately."
        ),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _load_coco(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"source COCO is not valid JSON: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("source COCO root must be a mapping")
    return payload


def _unique_records(
    payload: Mapping[str, Any],
    key: str,
    label: str,
) -> list[Mapping[str, Any]]:
    value = payload.get(key)
    if not isinstance(value, list) or not value or not all(
        isinstance(item, Mapping) for item in value
    ):
        raise ValueError(f"source COCO {key} must be a non-empty list of mappings")
    identifiers = [_integer(item.get("id"), f"{label} id") for item in value]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"source COCO contains duplicate {label} IDs")
    return value


def _validated_categories(
    payload: Mapping[str, Any],
    class_names: tuple[str, ...],
) -> list[Mapping[str, Any]]:
    categories = _unique_records(payload, "categories", "category")
    by_name: dict[str, Mapping[str, Any]] = {}
    for category in categories:
        name = category.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("source COCO category name must be non-empty")
        if name in by_name:
            raise ValueError("source COCO contains duplicate category names")
        by_name[name] = category
    if set(by_name) != set(class_names):
        raise ValueError("source COCO categories do not match the road-damage contract")
    return [by_name[name] for name in class_names]


def _validated_class_names(classes: Sequence[str]) -> tuple[str, ...]:
    if isinstance(classes, (str, bytes)):
        raise ValueError("overfit classes must be a sequence of class names")
    class_names = tuple(classes)
    if not class_names or any(
        not isinstance(name, str) or not name.strip() for name in class_names
    ):
        raise ValueError("overfit classes must contain non-empty strings")
    class_names = tuple(name.strip() for name in class_names)
    if len(set(class_names)) != len(class_names):
        raise ValueError("overfit classes must be unique")
    return class_names


def _validate_class_image_support(
    class_names: Sequence[str],
    class_image_support: Mapping[str, int],
    *,
    minimum_images_per_class: int,
) -> None:
    for class_name in class_names:
        observed = class_image_support.get(class_name, 0)
        if observed < minimum_images_per_class:
            raise ValueError(
                f"{class_name} has {observed} source image(s); the controlled "
                f"subset requires at least {minimum_images_per_class} images"
            )


def _balanced_class_image_targets(
    positive_target: int,
    class_order: Sequence[str],
    class_image_support: Mapping[str, int],
) -> Counter[str]:
    targets: Counter[str] = Counter()
    for _ in range(positive_target):
        available = [
            class_name
            for class_name in class_order
            if targets[class_name] < class_image_support[class_name]
        ]
        if not available:
            raise ValueError(
                "source class-image support cannot fill the positive subset"
            )
        chosen = min(
            available,
            key=lambda name: (targets[name], class_order.index(name)),
        )
        targets[chosen] += 1
    return targets


def _select_balanced_positive_images(
    positive_ids: Sequence[int],
    annotations_by_image: Mapping[int, Sequence[Mapping[str, Any]]],
    image_classes: Mapping[int, set[str]],
    selected: set[int],
    reasons: dict[int, set[str]],
    positive_target: int,
    seed: int,
    *,
    class_order: Sequence[str],
    class_image_targets: Mapping[str, int],
) -> Counter[str]:
    selected_class_images: Counter[str] = Counter()
    while len(selected) < positive_target:
        unmet = [
            class_name
            for class_name in class_order
            if selected_class_images[class_name]
            < class_image_targets[class_name]
        ]
        if not unmet:
            break
        class_name = min(
            unmet,
            key=lambda name: (
                selected_class_images[name] / class_image_targets[name],
                class_order.index(name),
            ),
        )
        candidates = [
            image_id
            for image_id in positive_ids
            if image_id not in selected and class_name in image_classes[image_id]
        ]
        if not candidates:
            break
        chosen = min(
            candidates,
            key=lambda image_id: _density_rank(
                image_id,
                annotations_by_image,
                image_classes,
                seed,
            ),
        )
        _record_selection(
            chosen,
            selected,
            selected_class_images,
            image_classes,
            reasons,
            reason=f"class_balance:{class_name}",
        )
    while len(selected) < positive_target:
        candidates = [
            image_id for image_id in positive_ids if image_id not in selected
        ]
        if not candidates:
            break
        chosen = min(
            candidates,
            key=lambda image_id: (
                min(
                    selected_class_images[name]
                    / max(1, class_image_targets[name])
                    for name in image_classes[image_id]
                ),
                len(annotations_by_image[image_id]),
                _stable_rank(seed, image_id),
                image_id,
            ),
        )
        _record_selection(
            chosen,
            selected,
            selected_class_images,
            image_classes,
            reasons,
            reason="balanced_low_density_fill",
        )
    return selected_class_images


def _density_rank(
    image_id: int,
    annotations_by_image: Mapping[int, Sequence[Mapping[str, Any]]],
    image_classes: Mapping[int, set[str]],
    seed: int,
) -> tuple[int, int, int, str, int]:
    annotations = annotations_by_image[image_id]
    return (
        len(annotations),
        -int(_has_irregular_mask(annotations)),
        -len(image_classes[image_id]),
        _stable_rank(seed, image_id),
        image_id,
    )


def _record_selection(
    image_id: int,
    selected: set[int],
    selected_class_images: Counter[str],
    image_classes: Mapping[int, set[str]],
    reasons: dict[int, set[str]],
    *,
    reason: str,
) -> None:
    selected.add(image_id)
    selected_class_images.update(image_classes[image_id])
    reasons[image_id].add(reason)


def _has_exact_rectangle(annotations: Sequence[Mapping[str, Any]]) -> bool:
    return any(_annotation_is_exact_rectangle(annotation) for annotation in annotations)


def _has_irregular_mask(annotations: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        isinstance(annotation.get("segmentation"), Mapping)
        or not _annotation_is_exact_rectangle(annotation)
        for annotation in annotations
    )


def _annotation_is_exact_rectangle(annotation: Mapping[str, Any]) -> bool:
    segmentation = annotation.get("segmentation")
    bbox = annotation.get("bbox")
    if (
        not isinstance(segmentation, list)
        or len(segmentation) != 1
        or not isinstance(segmentation[0], list)
        or len(segmentation[0]) != 8
        or not isinstance(bbox, list)
        or len(bbox) != 4
    ):
        return False
    try:
        x, y, width, height = (float(value) for value in bbox)
        values = [float(value) for value in segmentation[0]]
    except (TypeError, ValueError):
        return False
    points = {(values[index], values[index + 1]) for index in range(0, 8, 2)}
    expected = {
        (x, y),
        (x + width, y),
        (x + width, y + height),
        (x, y + height),
    }
    return points == expected


def _stable_rank(seed: int, image_id: int) -> str:
    return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
