"""Read-only provenance reconstruction for frozen Stage-B COCO splits."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.data.stage_b_provenance_artifacts import publish_provenance_report
from src.data.stage_b_provenance_sources import SourceSpec

SCHEMA_VERSION = "1.0"
DEFAULT_SPLITS = ("train", "val", "test")
_CANONICAL_CLASSES = (
    "Pothole",
    "Manhole",
    "Alligator Crack",
    "Patch",
    "Longitudinal Crack",
    "Transverse Crack",
)
_CANONICAL_BY_KEY = {
    " ".join(name.lower().replace("-", " ").replace("_", " ").split()): name
    for name in _CANONICAL_CLASSES
}


@dataclass(frozen=True)
class _SourceImage:
    spec: SourceSpec
    catalogue_id: str
    image: dict[str, Any]
    annotations: tuple[dict[str, Any], ...]
    category_names: dict[Any, str]
    sha256: str


def reconstruct_stage_b_provenance(
    splits_dir: str | Path,
    output_dir: str | Path,
    *,
    source_specs: Iterable[SourceSpec] | None = None,
    split_names: Iterable[str] = DEFAULT_SPLITS,
    source_discovery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct provenance and publish evidence without changing the dataset."""

    root = Path(splits_dir).resolve()
    destination = Path(output_dir).resolve()
    names = _validate_destination_and_splits(root, destination, split_names)
    specs = list(source_specs or [])
    if source_discovery is None:
        source_discovery = {
            "mode": "explicit_source_specs",
            "available_catalogs": len(specs),
            "available_source_datasets": sorted({spec.dataset for spec in specs}),
            "missing_expected_sources": [],
        }

    final_images, final_annotations, inputs = _load_split_records(root, names)
    source_index, catalogues = _load_source_catalogues(specs)
    image_records: list[dict[str, Any]] = []
    annotation_records: list[dict[str, Any]] = []

    for final_image in final_images:
        split = final_image["_split"]
        image_path = _safe_image_path(
            root / split / "images",
            str(final_image["file_name"]),
        )
        if not image_path.is_file():
            image_result = _unresolved_image(
                final_image,
                reason="split_image_file_missing",
                sha256=None,
            )
            image_records.append(image_result)
            annotation_records.extend(
                _annotations_for_unresolved_image(
                    final_annotations[(split, final_image["id"])],
                    final_image,
                    status="unresolved",
                    reason="source_image_unresolved",
                )
            )
            continue

        image_sha = _sha256_file(image_path)
        candidates = source_index.get(image_sha, [])
        final_image_annotations = final_annotations[(split, final_image["id"])]
        resolution = _resolve_source_image(
            final_image,
            final_image_annotations,
            candidates,
        )
        if resolution["status"] != "resolved":
            image_records.append(
                {
                    **_final_image_identity(final_image),
                    "sha256": image_sha,
                    **resolution,
                }
            )
            annotation_records.extend(
                _annotations_for_unresolved_image(
                    final_image_annotations,
                    final_image,
                    status=resolution["status"],
                    reason=(
                        "source_image_ambiguous"
                        if resolution["status"] == "ambiguous"
                        else "source_image_unresolved"
                    ),
                )
            )
            continue

        selected: _SourceImage = resolution.pop("_selected")
        image_records.append(
            {
                **_final_image_identity(final_image),
                "sha256": image_sha,
                **resolution,
                "source": _source_image_record(selected),
            }
        )
        annotation_records.extend(
            _resolve_annotations(
                final_image,
                final_image_annotations,
                selected,
            )
        )

    summary = _build_summary(image_records, annotation_records, specs)
    coverage = _build_coverage(image_records, annotation_records)
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "read_only_provenance_reconstruction",
        "algorithm": {
            "image_match": "sha256_exact_file_bytes",
            "annotation_match_priority": [
                "canonical_class_plus_exact_geometry",
                "canonical_class_plus_bbox",
            ],
            "perceptual_hash_enabled": False,
            "image_id_ranges_used": False,
        },
        "inputs": inputs,
        "source_discovery": source_discovery,
        "source_catalogues": catalogues,
        "summary": summary,
        "coverage": coverage,
        "exit_gate": _exit_gate(summary, specs),
        "images": image_records,
        "annotations": annotation_records,
    }
    publish_provenance_report(destination, report)
    return report


def _validate_destination_and_splits(
    root: Path,
    destination: Path,
    split_names: Iterable[str],
) -> tuple[str, ...]:
    if not root.is_dir():
        raise FileNotFoundError(f"Split directory does not exist: {root}")
    if destination == root or destination.is_relative_to(root):
        raise ValueError(
            f"Provenance output directory must not be inside the dataset: {destination}"
        )
    if destination.exists():
        raise FileExistsError(
            f"Provenance output directory already exists; choose a new path: "
            f"{destination}"
        )
    names = tuple(str(name).strip() for name in split_names)
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("split_names must contain unique non-empty names")
    return names


def _load_split_records(
    root: Path,
    split_names: tuple[str, ...],
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, Any], list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    images: list[dict[str, Any]] = []
    annotations: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    inputs: list[dict[str, Any]] = []
    expected_categories: tuple[tuple[Any, str], ...] | None = None
    for split in split_names:
        annotation_path = root / split / "annotations.json"
        coco = _load_coco(annotation_path)
        categories = _category_contract(coco["categories"], annotation_path)
        category_names = dict(categories)
        if expected_categories is None:
            expected_categories = categories
        elif categories != expected_categories:
            raise ValueError(
                f"Category contract differs in {annotation_path}; all splits must match"
            )
        image_ids = _unique_ids(coco["images"], f"{split} images")
        _unique_ids(coco["annotations"], f"{split} annotations")
        for image in coco["images"]:
            tagged = dict(image)
            tagged["_split"] = split
            images.append(tagged)
        for annotation in coco["annotations"]:
            image_id = annotation.get("image_id")
            if image_id not in image_ids:
                raise ValueError(
                    f"Annotation {annotation.get('id')} uses unknown image "
                    f"{image_id!r} in {annotation_path}"
                )
            tagged_annotation = dict(annotation)
            tagged_annotation["_category_name"] = category_names.get(
                annotation.get("category_id")
            )
            annotations[(split, image_id)].append(tagged_annotation)
        inputs.append(
            {
                "split": split,
                "path": f"{split}/annotations.json",
                "sha256": _sha256_file(annotation_path),
                "images": len(coco["images"]),
                "annotations": len(coco["annotations"]),
            }
        )
    return images, annotations, inputs


def _load_source_catalogues(
    specs: list[SourceSpec],
) -> tuple[dict[str, list[_SourceImage]], list[dict[str, Any]]]:
    index: dict[str, list[_SourceImage]] = defaultdict(list)
    reports: list[dict[str, Any]] = []
    for order, spec in enumerate(specs):
        coco_path = Path(spec.coco_path).resolve()
        images_dir = Path(spec.images_dir).resolve()
        if not coco_path.is_file():
            raise FileNotFoundError(f"Source annotation file does not exist: {coco_path}")
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Source image directory does not exist: {images_dir}")
        coco = _load_coco(coco_path)
        images_by_id = _unique_ids(coco["images"], f"{spec.dataset} images")
        _unique_ids(coco["annotations"], f"{spec.dataset} annotations")
        categories = dict(_category_contract(coco["categories"], coco_path))
        annotations_by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for annotation in coco["annotations"]:
            annotations_by_image[annotation.get("image_id")].append(annotation)

        catalogue_id = f"{spec.dataset}:{order}:{_sha256_file(coco_path)[:12]}"
        missing_images = 0
        indexed_images = 0
        for image_id, image in images_by_id.items():
            image_path = _safe_image_path(images_dir, str(image["file_name"]))
            if not image_path.is_file():
                missing_images += 1
                continue
            image_sha = _sha256_file(image_path)
            index[image_sha].append(
                _SourceImage(
                    spec=spec,
                    catalogue_id=catalogue_id,
                    image=image,
                    annotations=tuple(annotations_by_image.get(image_id, [])),
                    category_names=categories,
                    sha256=image_sha,
                )
            )
            indexed_images += 1
        reports.append(
            {
                "catalogue_id": catalogue_id,
                "dataset": spec.dataset,
                "version": spec.version,
                "annotation_path": str(coco_path),
                "annotation_sha256": _sha256_file(coco_path),
                "images_dir": str(images_dir),
                "images": len(coco["images"]),
                "indexed_images": indexed_images,
                "missing_image_files": missing_images,
                "annotations": len(coco["annotations"]),
                "preparation_method": spec.preparation_method,
                "original_annotation_type": spec.original_annotation_type,
                "geometry_transformed": spec.geometry_transformed,
                "licence_or_citation_reference": spec.licence_reference,
                "annotation_id_semantics": spec.annotation_id_semantics,
            }
        )
    return index, reports


def _resolve_source_image(
    final_image: dict[str, Any],
    final_annotations: list[dict[str, Any]],
    candidates: list[_SourceImage],
) -> dict[str, Any]:
    if not candidates:
        return {
            "status": "unresolved",
            "confidence": "none",
            "evidence": [],
            "reason": "no_exact_source_image_hash_match",
            "candidates": [],
        }
    if len(candidates) == 1:
        return {
            "status": "resolved",
            "confidence": "high",
            "evidence": ["sha256_exact_file_bytes"],
            "reason": None,
            "candidates": [_candidate_summary(candidates[0])],
            "_selected": candidates[0],
        }

    scored = [
        (
            _annotation_match_score(
                final_annotations,
                candidate.annotations,
                candidate.category_names,
            ),
            candidate,
        )
        for candidate in candidates
    ]
    best_score = max(score for score, _ in scored)
    best = [candidate for score, candidate in scored if score == best_score]
    if best_score[2] > 0 and len(best) == 1:
        return {
            "status": "resolved",
            "confidence": "high",
            "evidence": [
                "sha256_exact_file_bytes",
                "annotation_geometry_disambiguation",
            ],
            "reason": None,
            "candidates": [_candidate_summary(item) for item in candidates],
            "_selected": best[0],
        }
    return {
        "status": "ambiguous",
        "confidence": "none",
        "evidence": ["sha256_exact_file_bytes"],
        "reason": "multiple_equally_supported_sources",
        "candidates": [_candidate_summary(item) for item in candidates],
    }


def _resolve_annotations(
    final_image: dict[str, Any],
    final_annotations: list[dict[str, Any]],
    source_image: _SourceImage,
) -> list[dict[str, Any]]:
    matches = _match_annotation_set(
        final_annotations,
        source_image.annotations,
        source_image.category_names,
    )
    records: list[dict[str, Any]] = []
    for index, annotation in enumerate(final_annotations):
        base = _final_annotation_identity(annotation, final_image)
        match = matches.get(index)
        if match is None:
            records.append(
                {
                    **base,
                    "status": "unresolved",
                    "confidence": "none",
                    "evidence": ["sha256_exact_file_bytes"],
                    "reason": "no_source_annotation_geometry_match",
                    "source": _source_image_record(source_image),
                }
            )
            continue
        source_annotation, match_kind = match
        source = _source_image_record(source_image)
        if source_image.spec.annotation_id_semantics == "original":
            source["original_annotation_id"] = source_annotation.get("id")
            source["derived_annotation_id"] = None
        else:
            source["original_annotation_id"] = None
            source["derived_annotation_id"] = source_annotation.get("id")
        source["annotation_id_semantics"] = (
            source_image.spec.annotation_id_semantics
        )
        records.append(
            {
                **base,
                "status": "resolved",
                "confidence": "high" if match_kind == "exact_geometry" else "medium",
                "evidence": [
                    "sha256_exact_file_bytes",
                    (
                        "canonical_class_plus_exact_geometry"
                        if match_kind == "exact_geometry"
                        else "canonical_class_plus_bbox"
                    ),
                ],
                "reason": None,
                "source": source,
            }
        )
    return records


def _annotations_for_unresolved_image(
    annotations: list[dict[str, Any]],
    image: dict[str, Any],
    *,
    status: str,
    reason: str,
) -> list[dict[str, Any]]:
    return [
        {
            **_final_annotation_identity(annotation, image),
            "status": status,
            "confidence": "none",
            "evidence": [],
            "reason": reason,
        }
        for annotation in annotations
    ]


def _annotation_match_score(
    final_annotations: list[dict[str, Any]],
    source_annotations: tuple[dict[str, Any], ...],
    source_category_names: dict[Any, str],
) -> tuple[int, int, int]:
    matches = _match_annotation_set(
        final_annotations,
        source_annotations,
        source_category_names,
    )
    exact = sum(kind == "exact_geometry" for _, kind in matches.values())
    bbox = sum(kind == "bbox" for _, kind in matches.values())
    return exact, bbox, len(matches)


def _match_annotation_set(
    final_annotations: list[dict[str, Any]],
    source_annotations: tuple[dict[str, Any], ...],
    source_category_names: dict[Any, str],
) -> dict[int, tuple[dict[str, Any], str]]:
    final_category_names = {
        annotation.get("category_id"): _canonical_class_from_final(annotation)
        for annotation in final_annotations
    }
    available = set(range(len(source_annotations)))
    matches: dict[int, tuple[dict[str, Any], str]] = {}
    for match_kind in ("exact_geometry", "bbox"):
        for final_index, final_annotation in enumerate(final_annotations):
            if final_index in matches:
                continue
            final_class = final_category_names[final_annotation.get("category_id")]
            candidates = [
                source_index
                for source_index in available
                if _annotation_matches(
                    final_annotation,
                    final_class,
                    source_annotations[source_index],
                    source_category_names,
                    match_kind=match_kind,
                )
            ]
            if not candidates:
                continue
            selected_index = min(
                candidates,
                key=lambda item: str(source_annotations[item].get("id")),
            )
            available.remove(selected_index)
            matches[final_index] = (
                source_annotations[selected_index],
                match_kind,
            )
    return matches


def _annotation_matches(
    final_annotation: dict[str, Any],
    final_class: str,
    source_annotation: dict[str, Any],
    source_category_names: dict[Any, str],
    *,
    match_kind: str,
) -> bool:
    source_name = source_category_names.get(source_annotation.get("category_id"))
    if source_name is None or _canonical_class(source_name) != final_class:
        return False
    if _numeric_signature(final_annotation.get("bbox")) != _numeric_signature(
        source_annotation.get("bbox")
    ):
        return False
    if match_kind == "bbox":
        return True
    final_segmentation = final_annotation.get("segmentation")
    source_segmentation = source_annotation.get("segmentation")
    return bool(final_segmentation) and bool(source_segmentation) and (
        _numeric_signature(final_segmentation)
        == _numeric_signature(source_segmentation)
    )


def _canonical_class_from_final(annotation: dict[str, Any]) -> str:
    value = annotation.get("_category_name")
    if value is None:
        value = annotation.get("category_name")
    return _canonical_class(str(value or annotation.get("category_id")))


def _canonical_class(value: str) -> str:
    key = " ".join(value.strip().lower().replace("-", " ").replace("_", " ").split())
    return _CANONICAL_BY_KEY.get(key, key)


def _numeric_signature(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(
            (str(key), _numeric_signature(item))
            for key, item in sorted(value.items(), key=lambda entry: str(entry[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_numeric_signature(item) for item in value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    return str(value)


def _build_summary(
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    specs: list[SourceSpec],
) -> dict[str, Any]:
    image_statuses = Counter(item["status"] for item in images)
    annotation_statuses = Counter(item["status"] for item in annotations)
    metadata_complete = all(
        spec.version.strip().lower() not in {"", "unknown", "unspecified"}
        and bool(spec.licence_reference)
        for spec in specs
    )
    all_resolved = (
        image_statuses["resolved"] == len(images)
        and annotation_statuses["resolved"] == len(annotations)
    )
    return {
        "images_total": len(images),
        "images_resolved": image_statuses["resolved"],
        "images_ambiguous": image_statuses["ambiguous"],
        "images_unresolved": image_statuses["unresolved"],
        "annotations_total": len(annotations),
        "annotations_resolved": annotation_statuses["resolved"],
        "annotations_ambiguous": annotation_statuses["ambiguous"],
        "annotations_unresolved": annotation_statuses["unresolved"],
        "r2_exit_gate_passed": all_resolved and metadata_complete,
    }


def _build_coverage(
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved_images_by_source = Counter(
        item["source"]["dataset"]
        for item in images
        if item["status"] == "resolved"
    )
    resolved_annotations_by_source_and_class = Counter(
        (item["source"]["dataset"], item["category_name"])
        for item in annotations
        if item["status"] == "resolved"
    )
    unresolved_image_reasons = Counter(
        item["reason"] for item in images if item["status"] != "resolved"
    )
    unresolved_annotation_reasons = Counter(
        item["reason"] for item in annotations if item["status"] != "resolved"
    )
    return {
        "resolved_images_by_source": dict(sorted(resolved_images_by_source.items())),
        "resolved_annotations_by_source_and_class": [
            {
                "source_dataset": source_dataset,
                "category_name": category_name,
                "annotations": count,
            }
            for (source_dataset, category_name), count in sorted(
                resolved_annotations_by_source_and_class.items()
            )
        ],
        "unresolved_image_reasons": dict(sorted(unresolved_image_reasons.items())),
        "unresolved_annotation_reasons": dict(
            sorted(unresolved_annotation_reasons.items())
        ),
    }


def _exit_gate(
    summary: dict[str, Any],
    specs: list[SourceSpec],
) -> dict[str, Any]:
    incomplete = sorted(
        {
            spec.dataset
            for spec in specs
            if spec.version.strip().lower() in {"", "unknown", "unspecified"}
            or not spec.licence_reference
        }
    )
    return {
        "passed": summary["r2_exit_gate_passed"],
        "all_images_resolved": (
            summary["images_resolved"] == summary["images_total"]
        ),
        "all_annotations_resolved": (
            summary["annotations_resolved"] == summary["annotations_total"]
        ),
        "source_metadata_complete": not incomplete,
        "sources_with_incomplete_version_or_licence": incomplete,
        "unresolved_or_ambiguous_records_require_quarantine": (
            summary["images_ambiguous"]
            + summary["images_unresolved"]
            + summary["annotations_ambiguous"]
            + summary["annotations_unresolved"]
        ),
    }


def _source_image_record(source: _SourceImage) -> dict[str, Any]:
    return {
        "dataset": source.spec.dataset,
        "version": source.spec.version,
        "catalogue_id": source.catalogue_id,
        "original_image_id": source.image.get("id"),
        "original_file_name": source.image.get("file_name"),
        "preparation_method": source.spec.preparation_method,
        "original_annotation_type": source.spec.original_annotation_type,
        "geometry_transformed": source.spec.geometry_transformed,
        "licence_or_citation_reference": source.spec.licence_reference,
    }


def _candidate_summary(source: _SourceImage) -> dict[str, Any]:
    return {
        "dataset": source.spec.dataset,
        "version": source.spec.version,
        "catalogue_id": source.catalogue_id,
        "original_image_id": source.image.get("id"),
        "original_file_name": source.image.get("file_name"),
    }


def _final_image_identity(image: dict[str, Any]) -> dict[str, Any]:
    return {
        "split": image["_split"],
        "image_id": image.get("id"),
        "file_name": image.get("file_name"),
    }


def _final_annotation_identity(
    annotation: dict[str, Any],
    image: dict[str, Any],
) -> dict[str, Any]:
    return {
        "split": image["_split"],
        "image_id": image.get("id"),
        "annotation_id": annotation.get("id"),
        "category_id": annotation.get("category_id"),
        "category_name": annotation.get("_category_name"),
    }


def _unresolved_image(
    image: dict[str, Any],
    *,
    reason: str,
    sha256: str | None,
) -> dict[str, Any]:
    return {
        **_final_image_identity(image),
        "sha256": sha256,
        "status": "unresolved",
        "confidence": "none",
        "evidence": [],
        "reason": reason,
        "candidates": [],
    }


def _load_coco(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"COCO annotation file does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"COCO root must be an object: {path}")
    for key in ("images", "annotations", "categories"):
        if not isinstance(payload.get(key), list):
            raise ValueError(f"COCO field {key!r} must be a list: {path}")
    return payload


def _unique_ids(records: list[Any], label: str) -> dict[Any, dict[str, Any]]:
    result: dict[Any, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{label} record at index {index} is not an object")
        record_id = record.get("id")
        if record_id is None:
            raise ValueError(f"{label} record at index {index} has no id")
        if record_id in result:
            raise ValueError(f"Duplicate {label} id: {record_id!r}")
        result[record_id] = record
    return result


def _category_contract(
    categories: list[Any],
    path: Path,
) -> tuple[tuple[Any, str], ...]:
    result: list[tuple[Any, str]] = []
    seen: set[Any] = set()
    for index, category in enumerate(categories):
        if not isinstance(category, dict):
            raise ValueError(f"Category at index {index} is not an object in {path}")
        category_id = category.get("id")
        name = category.get("name")
        if category_id in seen or not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid or duplicate category at index {index} in {path}")
        seen.add(category_id)
        result.append((category_id, name.strip()))
    return tuple(sorted(result, key=lambda item: str(item[0])))


def _safe_image_path(images_dir: Path, file_name: str) -> Path:
    root = images_dir.resolve()
    path = (root / file_name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image file escapes its image directory: {file_name}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
