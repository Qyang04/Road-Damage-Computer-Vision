"""Read-only geometry and provenance audit for frozen COCO split datasets."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from shapely.ops import unary_union  # type: ignore[reportMissingModuleSource]

from src.data.segmentation_quality import (
    RECTANGLE_TOLERANCE,
    _analyze_polygon,
    _index_records,
    _is_exact_bbox_rectangle,
    _load_coco,
    _valid_bbox,
)

SCHEMA_VERSION = "1.0"
DEFAULT_SPLITS = ("train", "val", "test")
DEFAULT_NEAR_RECTANGLE_COVERAGE = 0.90
DEFAULT_NEAR_RECTANGLE_MAX_VERTICES = 6
DEFAULT_LOW_COVERAGE_THRESHOLD = 0.25
DEFAULT_QUERY_CAPACITY = 100
PROVENANCE_KEYS = ("dataset_source", "source", "source_name")
COVERAGE_BINS = (
    "[0.0,0.1)",
    "[0.1,0.25)",
    "[0.25,0.5)",
    "[0.5,0.75)",
    "[0.75,0.9)",
    "[0.9,1.0]",
    "(1.0,inf)",
)


@dataclass(frozen=True)
class GalleryCandidate:
    """One renderable annotation considered for deterministic review sampling."""

    split: str
    category_id: Any
    category_name: str
    annotation_id: Any
    image_id: Any
    file_name: str
    image_width: int
    image_height: int
    annotation: dict[str, Any]
    codes: tuple[str, ...]
    coverage_ratio: float | None
    canonical_vertex_count: int | None
    instances_in_image: int


def audit_stage_b_splits(
    splits_dir: str | Path,
    *,
    split_names: Iterable[str] = DEFAULT_SPLITS,
    rectangle_tolerance: float = RECTANGLE_TOLERANCE,
    near_rectangle_coverage: float = DEFAULT_NEAR_RECTANGLE_COVERAGE,
    near_rectangle_max_vertices: int = DEFAULT_NEAR_RECTANGLE_MAX_VERTICES,
    low_coverage_threshold: float = DEFAULT_LOW_COVERAGE_THRESHOLD,
    query_capacity: int = DEFAULT_QUERY_CAPACITY,
) -> dict[str, Any]:
    """Audit frozen COCO splits without modifying images or annotations."""

    report, _ = _audit_stage_b_splits(
        splits_dir,
        split_names=split_names,
        rectangle_tolerance=rectangle_tolerance,
        near_rectangle_coverage=near_rectangle_coverage,
        near_rectangle_max_vertices=near_rectangle_max_vertices,
        low_coverage_threshold=low_coverage_threshold,
        query_capacity=query_capacity,
    )
    return report


def generate_stage_b_mask_audit(
    splits_dir: str | Path,
    output_dir: str | Path,
    *,
    split_names: Iterable[str] = DEFAULT_SPLITS,
    samples_per_class: int = 12,
    seed: int = 42,
    rectangle_tolerance: float = RECTANGLE_TOLERANCE,
    near_rectangle_coverage: float = DEFAULT_NEAR_RECTANGLE_COVERAGE,
    near_rectangle_max_vertices: int = DEFAULT_NEAR_RECTANGLE_MAX_VERTICES,
    low_coverage_threshold: float = DEFAULT_LOW_COVERAGE_THRESHOLD,
    query_capacity: int = DEFAULT_QUERY_CAPACITY,
) -> dict[str, Any]:
    """Audit splits and atomically publish reports plus review previews."""

    from src.data.stage_b_mask_artifacts import publish_stage_b_mask_audit

    root = Path(splits_dir).resolve()
    destination = Path(output_dir).resolve()
    report, candidates = _audit_stage_b_splits(
        root,
        split_names=split_names,
        rectangle_tolerance=rectangle_tolerance,
        near_rectangle_coverage=near_rectangle_coverage,
        near_rectangle_max_vertices=near_rectangle_max_vertices,
        low_coverage_threshold=low_coverage_threshold,
        query_capacity=query_capacity,
    )
    manifest = publish_stage_b_mask_audit(
        splits_dir=root,
        output_dir=destination,
        report=report,
        candidates=candidates,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    return {"report": report, "manifest": manifest}


def _audit_stage_b_splits(
    splits_dir: str | Path,
    *,
    split_names: Iterable[str],
    rectangle_tolerance: float,
    near_rectangle_coverage: float,
    near_rectangle_max_vertices: int,
    low_coverage_threshold: float,
    query_capacity: int,
) -> tuple[dict[str, Any], list[GalleryCandidate]]:
    root = Path(splits_dir).resolve()
    names = _validate_options(
        root,
        split_names=split_names,
        rectangle_tolerance=rectangle_tolerance,
        near_rectangle_coverage=near_rectangle_coverage,
        near_rectangle_max_vertices=near_rectangle_max_vertices,
        low_coverage_threshold=low_coverage_threshold,
        query_capacity=query_capacity,
    )
    totals = _new_metrics()
    inputs: list[dict[str, Any]] = []
    split_reports: list[dict[str, Any]] = []
    class_metrics: dict[tuple[Any, str], dict[str, Any]] = {}
    class_images: dict[tuple[Any, str], set[tuple[str, Any]]] = {}
    suspicious: list[dict[str, Any]] = []
    suspicious_images: list[dict[str, Any]] = []
    candidates: list[GalleryCandidate] = []
    expected_categories: tuple[tuple[Any, str], ...] | None = None
    provenance = {
        "annotation_records_with_provenance": 0,
        "annotations_missing_provenance": 0,
        "image_records_with_provenance": 0,
        "images_missing_provenance": 0,
        "recognized_keys": list(PROVENANCE_KEYS),
    }

    for split in names:
        annotation_path = root / split / "annotations.json"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing {split} annotation file: {annotation_path}")
        input_bytes = annotation_path.read_bytes()
        coco = _load_coco(input_bytes, annotation_path)
        categories = _category_contract(coco["categories"], annotation_path)
        if expected_categories is None:
            expected_categories = categories
            for key in categories:
                class_metrics[key] = _new_metrics(include_images=False)
                class_images[key] = set()
        elif categories != expected_categories:
            raise ValueError(
                f"Category contract differs in {annotation_path}; all splits must match"
            )

        images_by_id = _index_records(coco["images"], f"{split} images")
        _index_records(coco["annotations"], f"{split} annotations")
        category_names = dict(categories)
        instances_by_image: Counter[Any] = Counter()
        split_metrics = _new_metrics()
        split_suspicious: list[dict[str, Any]] = []
        missing_image_ids: set[Any] = set()

        for image in images_by_id.values():
            _increment_image_metrics(totals, split_metrics)
            has_provenance = _has_provenance(image)
            provenance[
                "image_records_with_provenance"
                if has_provenance
                else "images_missing_provenance"
            ] += 1
            image_path = _resolve_image_path(root, split, image)
            if not image_path.is_file():
                split_metrics["missing_image_files"] += 1
                totals["missing_image_files"] += 1
                missing_image_ids.add(image.get("id"))

        for annotation_index, annotation in enumerate(coco["annotations"]):
            if not isinstance(annotation, dict):
                raise ValueError(
                    f"Annotation at index {annotation_index} is not an object in "
                    f"{annotation_path}"
                )
            category_id = annotation.get("category_id")
            if category_id not in category_names:
                raise ValueError(
                    f"Annotation {annotation.get('id')} uses unknown category "
                    f"{category_id!r} in {annotation_path}"
                )
            image_id = annotation.get("image_id")
            image = images_by_id.get(image_id)
            if image is None:
                raise ValueError(
                    f"Annotation {annotation.get('id')} uses unknown image "
                    f"{image_id!r} in {annotation_path}"
                )

            category_key = (category_id, category_names[category_id])
            metrics = class_metrics[category_key]
            instances_by_image[image_id] += 1
            class_images[category_key].add((split, image_id))
            for target in (totals, split_metrics, metrics):
                target["annotations"] += 1
            has_provenance = _has_provenance(annotation)
            provenance[
                "annotation_records_with_provenance"
                if has_provenance
                else "annotations_missing_provenance"
            ] += 1

            observation = _analyze_annotation(
                annotation,
                image=image,
                rectangle_tolerance=rectangle_tolerance,
                near_rectangle_coverage=near_rectangle_coverage,
                near_rectangle_max_vertices=near_rectangle_max_vertices,
                low_coverage_threshold=low_coverage_threshold,
            )
            _merge_observation((totals, split_metrics, metrics), observation)
            finding = _suspicious_record(
                split=split,
                annotation=annotation,
                image=image,
                category_name=category_key[1],
                observation=observation,
            )
            if finding is not None:
                suspicious.append(finding)
                split_suspicious.append(finding)
            if observation["renderable"]:
                candidates.append(
                    GalleryCandidate(
                        split=split,
                        category_id=category_id,
                        category_name=category_key[1],
                        annotation_id=annotation.get("id"),
                        image_id=image_id,
                        file_name=str(image["file_name"]),
                        image_width=int(image["width"]),
                        image_height=int(image["height"]),
                        annotation=annotation,
                        codes=tuple(observation["codes"]),
                        coverage_ratio=observation["coverage_ratio"],
                        canonical_vertex_count=observation[
                            "canonical_vertex_count"
                        ],
                        instances_in_image=0,
                    )
                )

        all_instance_counts = [
            int(instances_by_image.get(image_id, 0)) for image_id in images_by_id
        ]
        zero_count = sum(count == 0 for count in all_instance_counts)
        totals["zero_instance_images"] += zero_count
        split_metrics["zero_instance_images"] = zero_count
        dense_images = [
            {
                "image_id": image_id,
                "file_name": str(images_by_id[image_id]["file_name"]),
                "instances": int(count),
            }
            for image_id, count in instances_by_image.items()
            if count > query_capacity
        ]
        dense_images.sort(key=lambda item: (-item["instances"], str(item["image_id"])))
        for image_id, image in images_by_id.items():
            count = int(instances_by_image.get(image_id, 0))
            codes = []
            if image_id in missing_image_ids:
                codes.append("missing_image_file")
            if count == 0:
                codes.append("zero_instance_image")
            if count > query_capacity:
                codes.append("over_query_capacity")
            if codes:
                suspicious_images.append(
                    {
                        "split": split,
                        "image_id": image_id,
                        "file_name": str(image["file_name"]),
                        "instances": count,
                        "codes": codes,
                    }
                )
        split_metrics["instances_per_image"] = _percentiles(all_instance_counts)
        split_metrics["images_over_query_capacity"] = dense_images
        split_metrics["suspicious_annotation_count"] = len(split_suspicious)
        split_metrics["split"] = split
        split_reports.append(split_metrics)
        inputs.append(
            {
                "split": split,
                "path": f"{split}/annotations.json",
                "sha256": hashlib.sha256(input_bytes).hexdigest(),
                "image_count": len(coco["images"]),
                "annotation_count": len(coco["annotations"]),
            }
        )
        candidates = [
            candidate
            if candidate.split != split
            else GalleryCandidate(
                **{
                    **candidate.__dict__,
                    "instances_in_image": int(
                        instances_by_image.get(candidate.image_id, 0)
                    ),
                }
            )
            for candidate in candidates
        ]

    for key, image_keys in class_images.items():
        class_metrics[key]["images"] = len(image_keys)
    classes = [
        {"category_id": category_id, "category_name": name, **class_metrics[(category_id, name)]}
        for category_id, name in expected_categories or ()
    ]
    suspicious.sort(key=_suspicious_sort_key)
    suspicious_images.sort(key=_suspicious_image_sort_key)
    candidates.sort(key=_candidate_sort_key)
    return (
        {
            "schema_version": SCHEMA_VERSION,
            "algorithm": {
                "exact_rectangle_tolerance": rectangle_tolerance,
                "low_coverage_threshold": low_coverage_threshold,
                "near_rectangle_coverage": near_rectangle_coverage,
                "near_rectangle_max_vertices": near_rectangle_max_vertices,
                "query_capacity": query_capacity,
                "rle_geometry_decoded": False,
            },
            "inputs": inputs,
            "totals": totals,
            "splits": split_reports,
            "classes": classes,
            "provenance": provenance,
            "suspicious_annotations": suspicious,
            "suspicious_images": suspicious_images,
            "read_only": {
                "annotations_rewritten": 0,
                "annotations_deleted": 0,
                "images_rewritten": 0,
                "images_deleted": 0,
            },
        },
        candidates,
    )


def _validate_options(
    root: Path,
    *,
    split_names: Iterable[str],
    rectangle_tolerance: float,
    near_rectangle_coverage: float,
    near_rectangle_max_vertices: int,
    low_coverage_threshold: float,
    query_capacity: int,
) -> tuple[str, ...]:
    if not root.is_dir():
        raise FileNotFoundError(f"Split dataset directory does not exist: {root}")
    names = tuple(split_names)
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("split_names must contain at least one non-empty split name")
    if len(set(names)) != len(names):
        raise ValueError("split_names must not contain duplicates")
    if rectangle_tolerance <= 0 or not math.isfinite(rectangle_tolerance):
        raise ValueError("rectangle_tolerance must be a finite positive number")
    if not 0 < near_rectangle_coverage <= 1:
        raise ValueError("near_rectangle_coverage must be in (0, 1]")
    if near_rectangle_max_vertices < 4:
        raise ValueError("near_rectangle_max_vertices must be at least 4")
    if not 0 < low_coverage_threshold < 1:
        raise ValueError("low_coverage_threshold must be in (0, 1)")
    if query_capacity < 1:
        raise ValueError("query_capacity must be positive")
    return names


def _category_contract(categories: list, path: Path) -> tuple[tuple[Any, str], ...]:
    indexed = _index_records(categories, f"categories in {path}")
    contract = tuple((category_id, str(item.get("name", category_id))) for category_id, item in indexed.items())
    if not contract:
        raise ValueError(f"COCO categories must not be empty in {path}")
    return contract


def _analyze_annotation(
    annotation: dict[str, Any],
    *,
    image: dict[str, Any],
    rectangle_tolerance: float,
    near_rectangle_coverage: float,
    near_rectangle_max_vertices: int,
    low_coverage_threshold: float,
) -> dict[str, Any]:
    result = _blank_observation()
    segmentation = annotation.get("segmentation")
    bbox = _valid_bbox(annotation.get("bbox"))
    width = _positive_dimension(image.get("width"))
    height = _positive_dimension(image.get("height"))
    if not isinstance(segmentation, (list, dict)):
        result["unsupported_segmentations"] = 1
        result["codes"].append("unsupported_segmentation")
        return result
    if isinstance(segmentation, dict):
        result["rle_annotations"] = 1
        result["codes"].append("rle_segmentation")
        return result
    if not segmentation:
        result["empty_segmentations"] = 1
        result["codes"].append("empty_segmentation")
        return result

    result["polygon_annotations"] = 1
    result["component_count_histogram"][str(len(segmentation))] = 1
    if len(segmentation) > 1:
        result["multipart_annotations"] = 1
        result["codes"].append("multipart_segmentation")

    shapes = []
    points_by_component: list[tuple[tuple[float, float], ...]] = []
    observations = []
    for component in segmentation:
        observation = _analyze_polygon(
            component,
            width=width,
            height=height,
            tolerance=rectangle_tolerance,
        )
        observations.append(observation)
        canonical = observation["canonical_vertices"]
        if canonical is not None:
            result["canonical_vertex_histogram"][str(canonical)] = (
                result["canonical_vertex_histogram"].get(str(canonical), 0) + 1
            )
        if observation["codes"]:
            result["invalid_polygon_annotations"] = 1
            result["codes"].extend(observation["codes"])
        else:
            shapes.append(observation["shape"])
            points_by_component.append(observation["points"])

    if len(segmentation) == 1 and observations[0]["canonical_vertices"] == 4:
        result["four_vertex_annotations"] = 1
        result["codes"].append("four_vertex_polygon")
    if result["invalid_polygon_annotations"]:
        result["codes"] = list(dict.fromkeys(result["codes"]))
        result["canonical_vertex_count"] = observations[0]["canonical_vertices"]
        result["renderable"] = _renderable_polygon(segmentation, bbox)
        return result
    if bbox is None:
        result["invalid_bbox_annotations"] = 1
        result["codes"].append("invalid_bbox")
        return result

    coverage = float(unary_union(shapes).area / (bbox[2] * bbox[3]))
    result["coverage_observations"] = 1
    result["coverage_ratio"] = coverage
    result["coverage_histogram"][_coverage_bin(coverage)] = 1
    result["canonical_vertex_count"] = sum(
        int(item["canonical_vertices"]) for item in observations
    )
    exact = len(points_by_component) == 1 and _is_exact_bbox_rectangle(
        points_by_component[0],
        bbox,
        rectangle_tolerance,
    )
    if exact:
        result["exact_bbox_rectangles"] = 1
        result["codes"].append("exact_bbox_rectangle")
    elif (
        len(points_by_component) == 1
        and result["canonical_vertex_count"] <= near_rectangle_max_vertices
        and coverage >= near_rectangle_coverage
    ):
        result["near_bbox_rectangles"] = 1
        result["codes"].append("near_bbox_rectangle")
    if coverage < low_coverage_threshold:
        result["low_coverage_annotations"] = 1
        result["codes"].append("low_bbox_coverage")
    result["codes"] = list(dict.fromkeys(result["codes"]))
    result["renderable"] = _renderable_polygon(segmentation, bbox)
    return result


def _blank_observation() -> dict[str, Any]:
    return {
        "polygon_annotations": 0,
        "rle_annotations": 0,
        "empty_segmentations": 0,
        "unsupported_segmentations": 0,
        "multipart_annotations": 0,
        "invalid_polygon_annotations": 0,
        "invalid_bbox_annotations": 0,
        "four_vertex_annotations": 0,
        "exact_bbox_rectangles": 0,
        "near_bbox_rectangles": 0,
        "low_coverage_annotations": 0,
        "coverage_observations": 0,
        "canonical_vertex_histogram": {},
        "component_count_histogram": {},
        "coverage_histogram": {label: 0 for label in COVERAGE_BINS},
        "coverage_ratio": None,
        "canonical_vertex_count": None,
        "codes": [],
        "renderable": False,
    }


def _new_metrics(*, include_images: bool = True) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "annotations": 0,
        "polygon_annotations": 0,
        "rle_annotations": 0,
        "empty_segmentations": 0,
        "unsupported_segmentations": 0,
        "multipart_annotations": 0,
        "invalid_polygon_annotations": 0,
        "invalid_bbox_annotations": 0,
        "four_vertex_annotations": 0,
        "exact_bbox_rectangles": 0,
        "near_bbox_rectangles": 0,
        "low_coverage_annotations": 0,
        "coverage_observations": 0,
        "missing_image_files": 0,
        "canonical_vertex_histogram": {},
        "component_count_histogram": {},
        "coverage_histogram": {label: 0 for label in COVERAGE_BINS},
    }
    if include_images:
        metrics["images"] = 0
        metrics["zero_instance_images"] = 0
    return metrics


def _merge_observation(
    targets: tuple[dict[str, Any], ...],
    observation: dict[str, Any],
) -> None:
    ignored = {"coverage_ratio", "canonical_vertex_count", "codes", "renderable"}
    for key, value in observation.items():
        if key in ignored:
            continue
        for target in targets:
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    target[key][nested_key] = (
                        target[key].get(nested_key, 0) + nested_value
                    )
            else:
                target[key] += value


def _suspicious_record(
    *,
    split: str,
    annotation: dict[str, Any],
    image: dict[str, Any],
    category_name: str,
    observation: dict[str, Any],
) -> dict[str, Any] | None:
    if not observation["codes"]:
        return None
    return {
        "split": split,
        "annotation_id": annotation.get("id"),
        "image_id": annotation.get("image_id"),
        "file_name": str(image.get("file_name")),
        "category_id": annotation.get("category_id"),
        "category_name": category_name,
        "codes": sorted(observation["codes"]),
        "canonical_vertex_count": observation["canonical_vertex_count"],
        "coverage_ratio": observation["coverage_ratio"],
    }


def _increment_image_metrics(*targets: dict[str, Any]) -> None:
    for target in targets:
        target["images"] += 1


def _resolve_image_path(root: Path, split: str, image: dict[str, Any]) -> Path:
    file_name = image.get("file_name")
    if not isinstance(file_name, str) or not file_name:
        raise ValueError(f"Image {image.get('id')} has an invalid file_name")
    images_dir = (root / split / "images").resolve()
    image_path = (images_dir / file_name).resolve()
    if not image_path.is_relative_to(images_dir):
        raise ValueError(f"Image path escapes {images_dir}: {file_name}")
    return image_path


def _positive_dimension(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    ):
        return float(value)
    return None


def _renderable_polygon(segmentation: list, bbox: tuple[float, ...] | None) -> bool:
    return bbox is not None and all(
        isinstance(component, list)
        and len(component) >= 6
        and len(component) % 2 == 0
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in component
        )
        for component in segmentation
    )


def _has_provenance(record: dict[str, Any]) -> bool:
    return any(record.get(key) not in (None, "") for key in PROVENANCE_KEYS)


def _coverage_bin(value: float) -> str:
    if value < 0.1:
        return COVERAGE_BINS[0]
    if value < 0.25:
        return COVERAGE_BINS[1]
    if value < 0.5:
        return COVERAGE_BINS[2]
    if value < 0.75:
        return COVERAGE_BINS[3]
    if value < 0.9:
        return COVERAGE_BINS[4]
    if value <= 1.0:
        return COVERAGE_BINS[5]
    return COVERAGE_BINS[6]


def _percentiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {"p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    ordered = sorted(values)

    def nearest_rank(percent: int) -> int:
        index = max(0, math.ceil(percent / 100 * len(ordered)) - 1)
        return int(ordered[index])

    return {
        "p50": nearest_rank(50),
        "p90": nearest_rank(90),
        "p95": nearest_rank(95),
        "p99": nearest_rank(99),
        "max": int(ordered[-1]),
    }


def _suspicious_sort_key(item: dict[str, Any]) -> tuple[str, str, str]:
    return item["split"], str(item["image_id"]), str(item["annotation_id"])


def _candidate_sort_key(candidate: GalleryCandidate) -> tuple[str, str, str]:
    return candidate.split, str(candidate.image_id), str(candidate.annotation_id)


def _suspicious_image_sort_key(item: dict[str, Any]) -> tuple[str, str]:
    return item["split"], str(item["image_id"])
