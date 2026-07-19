"""Read-only geometry audit for raw COCO segmentation annotations.

The audit deliberately reports diagnostic evidence without accepting, rejecting,
filtering, or rewriting any annotation.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast

from shapely.geometry import Polygon  # type: ignore[reportMissingModuleSource]
from shapely.ops import unary_union  # type: ignore[reportMissingModuleSource]

SCHEMA_VERSION = "1.0"
RECTANGLE_TOLERANCE = 1e-6
COVERAGE_BINS = (
    "[0.0,0.1)",
    "[0.1,0.25)",
    "[0.25,0.5)",
    "[0.5,0.75)",
    "[0.75,0.9)",
    "[0.9,1.0]",
    "(1.0,inf)",
)


def audit_raw_annotations(
    raw_dir: str | Path,
    *,
    rectangle_tolerance: float = RECTANGLE_TOLERANCE,
) -> dict[str, Any]:
    """Audit every raw Roboflow COCO file below ``raw_dir``.

    Geometry problems are findings, not command failures. Structural failures
    that prevent a complete audit raise an exception rather than producing a
    partial or misleading report.
    """

    root = Path(raw_dir).resolve()
    annotation_files = find_raw_annotation_files(root)
    if rectangle_tolerance <= 0 or not math.isfinite(rectangle_tolerance):
        raise ValueError("rectangle_tolerance must be a finite positive number")

    inputs: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    totals = _new_metrics()
    grouped_metrics: dict[tuple[str, str, Any, str], dict[str, Any]] = {}

    for annotation_path in annotation_files:
        relative_path = annotation_path.relative_to(root)
        source, split = _source_and_split(relative_path)
        input_path = relative_path.as_posix()
        input_bytes = annotation_path.read_bytes()
        coco = _load_coco(input_bytes, annotation_path)
        file_metrics, file_groups, file_findings = _audit_coco(
            coco,
            input_path=input_path,
            source=source,
            split=split,
            rectangle_tolerance=rectangle_tolerance,
        )
        _merge_metrics(totals, file_metrics)
        for key, metrics in file_groups.items():
            target = grouped_metrics.setdefault(key, _new_metrics())
            _merge_metrics(target, metrics)
        findings.extend(file_findings)
        inputs.append(
            {
                "path": input_path,
                "sha256": hashlib.sha256(input_bytes).hexdigest(),
                "source": source,
                "split": split,
                "image_count": len(coco["images"]),
                "annotation_count": len(coco["annotations"]),
            }
        )

    groups = [
        {
            "source": source,
            "split": split,
            "category_id": category_id,
            "category_name": category_name,
            "metrics": metrics,
        }
        for (source, split, category_id, category_name), metrics in sorted(
            grouped_metrics.items(),
            key=lambda item: (
                item[0][0],
                item[0][1],
                str(item[0][2]),
                item[0][3],
            ),
        )
    ]
    findings.sort(key=_finding_sort_key)
    return {
        "schema_version": SCHEMA_VERSION,
        "algorithm": {
            "rectangle_tolerance": rectangle_tolerance,
            "coverage_bins": list(COVERAGE_BINS),
            "exact_bbox_rectangles_are_diagnostic_only": True,
            "rle_geometry_decoded": False,
        },
        "inputs": inputs,
        "totals": totals,
        "groups": groups,
        "findings": findings,
    }


def find_raw_annotation_files(raw_dir: str | Path) -> tuple[Path, ...]:
    """Return raw Roboflow annotation files in deterministic relative order."""

    root = Path(raw_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {root}")
    files = tuple(
        sorted(
            root.rglob("_annotations.coco.json"),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    )
    if not files:
        raise FileNotFoundError(
            f"No _annotations.coco.json files found under raw dataset directory: {root}"
        )
    return files


def format_audit_json(report: dict[str, Any]) -> str:
    """Serialize a report deterministically and reject non-finite values."""

    return json.dumps(
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def _source_and_split(relative_path: Path) -> tuple[str, str]:
    if len(relative_path.parts) < 3:
        raise ValueError(
            "Cannot derive source and split from raw annotation path: "
            f"{relative_path.as_posix()}"
        )
    return relative_path.parts[0], "/".join(relative_path.parts[1:-1])


def _load_coco(input_bytes: bytes, annotation_path: Path) -> dict[str, list]:
    try:
        coco = json.loads(input_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {annotation_path}: {exc}") from exc
    if not isinstance(coco, dict):
        raise ValueError(f"COCO document must be an object: {annotation_path}")
    for key in ("images", "categories", "annotations"):
        if not isinstance(coco.get(key), list):
            raise ValueError(f"COCO {key} must be a list in {annotation_path}")
    return coco


def _audit_coco(
    coco: dict[str, list],
    *,
    input_path: str,
    source: str,
    split: str,
    rectangle_tolerance: float,
) -> tuple[
    dict[str, Any],
    dict[tuple[str, str, Any, str], dict[str, Any]],
    list[dict[str, Any]],
]:
    metrics = _new_metrics()
    groups: dict[tuple[str, str, Any, str], dict[str, Any]] = {}
    findings: list[dict[str, Any]] = []
    images_by_id = _index_records(coco["images"], "images")
    categories_by_record_id = _index_records(coco["categories"], "categories")
    _index_records(coco["annotations"], "annotations")
    categories_by_id = {
        category.get("id"): str(category.get("name", category.get("id")))
        for category in categories_by_record_id.values()
    }

    for annotation_index, annotation in enumerate(coco["annotations"]):
        if not isinstance(annotation, dict):
            raise ValueError(
                f"Annotation at index {annotation_index} is not an object in {input_path}"
            )
        category_id = annotation.get("category_id")
        category_name = categories_by_id.get(category_id, f"UNKNOWN:{category_id}")
        group_key = (source, split, category_id, category_name)
        group = groups.setdefault(group_key, _new_metrics())
        _increment(metrics, group, key="annotations")
        context = {
            "input_path": input_path,
            "annotation_index": annotation_index,
            "annotation_id": annotation.get("id"),
            "image_id": annotation.get("image_id"),
            "category_id": category_id,
        }

        if category_id not in categories_by_id:
            _record(findings, (metrics, group), "unknown_category_id", context)
        image = images_by_id.get(annotation.get("image_id"))
        if image is None:
            _record(findings, (metrics, group), "unknown_image_id", context)
        width, height = _image_dimensions(image)
        if image is not None and (width is None or height is None):
            _record(findings, (metrics, group), "invalid_image_dimensions", context)

        bbox = _valid_bbox(annotation.get("bbox"))
        if bbox is None:
            _record(findings, (metrics, group), "invalid_bbox", context)

        if "segmentation" not in annotation or annotation["segmentation"] is None:
            _increment(metrics, group, key="missing_segmentations")
            _record(findings, (metrics, group), "missing_segmentation", context)
            continue

        segmentation = annotation["segmentation"]
        if isinstance(segmentation, dict):
            _increment(metrics, group, key="rle_annotations")
            _record(findings, (metrics, group), "rle_segmentation", context)
            continue
        if not isinstance(segmentation, list):
            _increment(metrics, group, key="unsupported_segmentations")
            _record(
                findings,
                (metrics, group),
                "unsupported_segmentation_type",
                context,
            )
            continue
        if not segmentation:
            _increment(metrics, group, key="empty_segmentations")
            _record(findings, (metrics, group), "empty_segmentation", context)
            continue

        _increment(metrics, group, key="polygon_annotations")
        if len(segmentation) > 1:
            _increment(metrics, group, key="multipart_annotations")

        valid_parts: list[
            tuple[Polygon, tuple[tuple[float, float], ...], dict[str, Any]]
        ] = []
        annotation_has_invalid_component = False
        for polygon_index, component in enumerate(segmentation):
            _increment(metrics, group, key="polygon_parts")
            observation = _analyze_polygon(
                component,
                width=width,
                height=height,
                tolerance=rectangle_tolerance,
            )
            if observation["listed_vertices"] is not None:
                _increment_histogram(
                    (metrics, group),
                    "listed_vertex_histogram",
                    str(observation["listed_vertices"]),
                )
            if observation["canonical_vertices"] is not None:
                _increment_histogram(
                    (metrics, group),
                    "canonical_vertex_histogram",
                    str(observation["canonical_vertices"]),
                )

            part_context = {**context, "polygon_index": polygon_index}
            if observation["codes"]:
                annotation_has_invalid_component = True
                _increment(metrics, group, key="invalid_polygon_parts")
                for code in observation["codes"]:
                    _record(findings, (metrics, group), code, part_context)
                _record(
                    findings,
                    (metrics, group),
                    "invalid_polygon_component",
                    part_context,
                )
                continue

            _increment(metrics, group, key="valid_polygon_parts")
            valid_parts.append(
                (observation["shape"], observation["points"], part_context)
            )

        if not annotation_has_invalid_component and bbox is not None:
            for _, points, part_context in valid_parts:
                _increment(metrics, group, key="eligible_rectangle_parts")
                if _is_exact_bbox_rectangle(points, bbox, rectangle_tolerance):
                    _increment(metrics, group, key="exact_bbox_rectangles")
                    _record(
                        findings,
                        (metrics, group),
                        "exact_bbox_rectangle",
                        part_context,
                    )

        if valid_parts and not annotation_has_invalid_component and bbox is not None:
            coverage = float(
                unary_union([shape for shape, _, _ in valid_parts]).area
                / (bbox[2] * bbox[3])
            )
            _increment(metrics, group, key="coverage_observations")
            _increment_histogram(
                (metrics, group),
                "coverage_histogram",
                _coverage_bin(coverage),
            )

    return metrics, groups, findings


def _index_records(records: list, label: str) -> dict[Any, dict]:
    indexed: dict[Any, dict] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{label} entry at index {index} is not an object")
        if "id" not in record:
            raise ValueError(f"{label} entry at index {index} is missing id")
        record_id = record["id"]
        try:
            if record_id in indexed:
                raise ValueError(f"Duplicate {label} id: {record_id!r}")
            indexed[record_id] = record
        except TypeError as exc:
            raise ValueError(
                f"{label} entry at index {index} has an unhashable id"
            ) from exc
    return indexed


def _image_dimensions(image: dict | None) -> tuple[float | None, float | None]:
    if image is None:
        return None, None
    width = image.get("width")
    height = image.get("height")
    if not _finite_number(width) or not _finite_number(height):
        return None, None
    width_number = cast(int | float, width)
    height_number = cast(int | float, height)
    if float(width_number) <= 0 or float(height_number) <= 0:
        return None, None
    return float(width_number), float(height_number)


def _valid_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(_finite_number(item) for item in value):
        return None
    x, y, width, height = (float(item) for item in value)
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def _analyze_polygon(
    component: Any,
    *,
    width: float | None,
    height: float | None,
    tolerance: float,
) -> dict[str, Any]:
    codes: list[str] = []
    if not isinstance(component, list):
        return _polygon_result(None, None, (), None, ("invalid_polygon_structure",))

    listed_vertices = len(component) // 2
    if len(component) % 2:
        codes.append("odd_coordinate_count")
    if not all(_finite_number(value) for value in component):
        if any(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not math.isfinite(float(value))
            for value in component
        ):
            codes.append("non_finite_coordinate")
        else:
            codes.append("non_numeric_coordinate")
    if codes:
        return _polygon_result(listed_vertices, None, (), None, tuple(codes))

    coordinates = [float(value) for value in component]
    points = list(zip(coordinates[0::2], coordinates[1::2]))
    if len(points) > 1 and _same_point(points[0], points[-1], tolerance):
        points = points[:-1]
    canonical_vertices = len(points)
    if canonical_vertices < 3 or len(_unique_points(points, tolerance)) < 3:
        codes.append("too_few_vertices")
    if width is not None and height is not None and any(
        x < 0 or x > width or y < 0 or y > height for x, y in points
    ):
        codes.append("out_of_frame_coordinate")

    shape: Polygon | None = None
    if len(points) >= 3:
        shape = Polygon(points)
        if shape.area <= 0:
            codes.append("zero_area_polygon")
        elif not shape.is_valid:
            codes.append("self_intersecting_polygon")
    if codes:
        shape = None
    return _polygon_result(
        listed_vertices,
        canonical_vertices,
        tuple(points),
        shape,
        tuple(dict.fromkeys(codes)),
    )


def _polygon_result(
    listed_vertices: int | None,
    canonical_vertices: int | None,
    points: tuple[tuple[float, float], ...] | tuple,
    shape: Polygon | None,
    codes: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "listed_vertices": listed_vertices,
        "canonical_vertices": canonical_vertices,
        "points": points,
        "shape": shape,
        "codes": codes,
    }


def _is_exact_bbox_rectangle(
    points: tuple[tuple[float, float], ...],
    bbox: tuple[float, float, float, float],
    tolerance: float,
) -> bool:
    unique = _unique_points(list(points), tolerance)
    if len(points) != 4 or len(unique) != 4:
        return False
    x, y, width, height = bbox
    expected = ((x, y), (x + width, y), (x + width, y + height), (x, y + height))
    return all(any(_same_point(point, corner, tolerance) for point in unique) for corner in expected)


def _unique_points(
    points: list[tuple[float, float]], tolerance: float
) -> tuple[tuple[float, float], ...]:
    unique: list[tuple[float, float]] = []
    for point in points:
        if not any(_same_point(point, existing, tolerance) for existing in unique):
            unique.append(point)
    return tuple(unique)


def _same_point(
    left: tuple[float, float], right: tuple[float, float], tolerance: float
) -> bool:
    return math.isclose(left[0], right[0], abs_tol=tolerance, rel_tol=0.0) and math.isclose(
        left[1], right[1], abs_tol=tolerance, rel_tol=0.0
    )


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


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


def _new_metrics() -> dict[str, Any]:
    return {
        "annotations": 0,
        "polygon_annotations": 0,
        "polygon_parts": 0,
        "valid_polygon_parts": 0,
        "invalid_polygon_parts": 0,
        "multipart_annotations": 0,
        "missing_segmentations": 0,
        "empty_segmentations": 0,
        "rle_annotations": 0,
        "unsupported_segmentations": 0,
        "exact_bbox_rectangles": 0,
        "eligible_rectangle_parts": 0,
        "coverage_observations": 0,
        "listed_vertex_histogram": {},
        "canonical_vertex_histogram": {},
        "coverage_histogram": {label: 0 for label in COVERAGE_BINS},
        "finding_counts": {},
    }


def _increment(*metrics: dict[str, Any], key: str) -> None:
    for metric in metrics:
        metric[key] += 1


def _increment_histogram(
    metrics: tuple[dict[str, Any], ...], histogram: str, key: str
) -> None:
    for metric in metrics:
        metric[histogram][key] = metric[histogram].get(key, 0) + 1


def _record(
    findings: list[dict[str, Any]],
    metrics: tuple[dict[str, Any], ...],
    code: str,
    context: dict[str, Any],
) -> None:
    finding = {"code": code, **context}
    findings.append(finding)
    _increment_histogram(metrics, "finding_counts", code)


def _merge_metrics(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                target[key][nested_key] = target[key].get(nested_key, 0) + nested_value
        else:
            target[key] += value


def _finding_sort_key(finding: dict[str, Any]) -> tuple[Any, ...]:
    return (
        finding["input_path"],
        finding.get("annotation_index", -1),
        finding.get("polygon_index", -1),
        finding["code"],
    )
