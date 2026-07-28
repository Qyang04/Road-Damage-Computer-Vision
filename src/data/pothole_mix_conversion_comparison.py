"""Compare raw Pothole-Mix crack masks with deterministic COCO conversion."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2  # type: ignore[reportMissingImports]
import numpy as np

from src.data.pothole_mix_conversion_artifacts import (
    publish_pothole_mix_conversion_comparison,
)
from src.data.pothole_mix_prepare import _extract_polygons_from_mask

SCHEMA_VERSION = "1.0"
MODE = "read_only_pothole_mix_crack_conversion_comparison"
FINAL_CLASS_ORDER = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)
POTHOLE_CLASS = "Pothole"
QUERY_CAPACITY = 100
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_DATASET_READ_ONLY_KEYS = (
    "annotations_deleted",
    "annotations_rewritten",
    "dataset_outputs_written",
    "images_deleted",
    "images_moved",
)


def compare_pothole_mix_crack_conversion(
    *,
    archive_path: str | Path,
    expected_sha256: str,
    audit_report_path: str | Path,
    taxonomy_decision_manifest_path: str | Path,
    output_dir: str | Path,
    samples_per_class: int = 12,
    seed: int = 42,
    min_area: float = 64.0,
    current_merge_gap_px: int = 7,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compare every frozen-scope crack pair directly from selected ZIP bytes."""

    archive_source = Path(archive_path).resolve()
    audit_path = Path(audit_report_path).resolve()
    taxonomy_path = Path(taxonomy_decision_manifest_path).resolve()
    destination = Path(output_dir).resolve()
    requested_hash = _validate_request(
        archive_source=archive_source,
        destination=destination,
        expected_sha256=expected_sha256,
        samples_per_class=samples_per_class,
        min_area=min_area,
        current_merge_gap_px=current_merge_gap_px,
    )
    observed_hash = _sha256_file(archive_source)
    if observed_hash != requested_hash:
        raise ValueError(
            f"Archive SHA-256 differs: expected {requested_hash}, "
            f"observed {observed_hash}"
        )
    audit = _load_json(
        audit_path,
        expected_mode="read_only_pothole_mix_selected_zip_audit",
        label="Pothole-Mix audit report",
    )
    taxonomy = _load_json(
        taxonomy_path,
        expected_mode="read_only_stage_b_taxonomy_decision",
        label="Stage-B taxonomy decision",
    )
    _validate_evidence(
        audit=audit,
        audit_path=audit_path,
        taxonomy=taxonomy,
        archive_sha256=observed_hash,
    )
    source_pairs = _validated_source_pairs(audit, taxonomy)
    compared: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(archive_source) as archive:
            for index, pair in enumerate(source_pairs, start=1):
                compared.append(
                    _compare_pair(
                        archive,
                        pair,
                        min_area=min_area,
                        current_merge_gap_px=current_merge_gap_px,
                    )
                )
                if progress_callback is not None and (
                    index == 1 or index % 50 == 0 or index == len(source_pairs)
                ):
                    progress_callback(
                        f"compared {index}/{len(source_pairs)} crack pairs"
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Archive is not a valid ZIP file: {archive_source}") from exc
    if _sha256_file(archive_source) != observed_hash:
        raise ValueError("Archive changed while comparison was running")

    report = _build_report(
        archive_source=archive_source,
        archive_sha256=observed_hash,
        audit_path=audit_path,
        taxonomy_path=taxonomy_path,
        taxonomy=taxonomy,
        compared=compared,
        min_area=min_area,
        current_merge_gap_px=current_merge_gap_px,
    )
    selected = _select_review_pairs(
        compared,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    manifest = publish_pothole_mix_conversion_comparison(
        archive_path=archive_source,
        output_dir=destination,
        report=report,
        selected=selected,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    return {"report": report, "manifest": manifest}


def _validate_request(
    *,
    archive_source: Path,
    destination: Path,
    expected_sha256: str,
    samples_per_class: int,
    min_area: float,
    current_merge_gap_px: int,
) -> str:
    if not archive_source.is_file():
        raise FileNotFoundError(
            f"Pothole-Mix selected archive does not exist: {archive_source}"
        )
    if destination.exists():
        raise FileExistsError(
            f"Conversion comparison output directory already exists: {destination}"
        )
    normalized = str(expected_sha256).strip()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            "expected_sha256 must contain 64 lowercase hexadecimal characters"
        )
    if not isinstance(samples_per_class, int) or samples_per_class <= 0:
        raise ValueError("samples_per_class must be a positive integer")
    if not isinstance(min_area, (int, float)) or min_area <= 0:
        raise ValueError("min_area must be positive")
    if not isinstance(current_merge_gap_px, int) or current_merge_gap_px <= 1:
        raise ValueError("current_merge_gap_px must be an integer greater than 1")
    return normalized


def _load_json(
    path: Path,
    *,
    expected_mode: str,
    label: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{label} schema_version must be {SCHEMA_VERSION!r}")
    if value.get("mode") != expected_mode:
        raise ValueError(f"{label} mode must be {expected_mode!r}")
    return value


def _validate_evidence(
    *,
    audit: dict[str, Any],
    audit_path: Path,
    taxonomy: dict[str, Any],
    archive_sha256: str,
) -> None:
    if audit.get("archive", {}).get("sha256") != archive_sha256:
        raise ValueError("Selected archive SHA-256 differs from the Pothole-Mix audit")
    if audit.get("totals", {}).get("mask_integrity_gate_passed") is not True:
        raise ValueError("Pothole-Mix audit raw-mask integrity gate did not pass")
    if audit.get("pairing", {}).get("pairing_gate_passed") is not True:
        raise ValueError("Pothole-Mix audit pairing gate did not pass")
    final_taxonomy = taxonomy.get("final_taxonomy")
    if (
        not isinstance(final_taxonomy, dict)
        or tuple(final_taxonomy.get("class_order", ())) != FINAL_CLASS_ORDER
    ):
        raise ValueError("Stage-B taxonomy must use the exact three-class crack order")
    if final_taxonomy.get("scope_frozen") is not True:
        raise ValueError("Stage-B taxonomy scope is not frozen")
    expected_class_ids = {
        class_name: index for index, class_name in enumerate(FINAL_CLASS_ORDER)
    }
    if final_taxonomy.get("class_ids") != expected_class_ids:
        raise ValueError("Stage-B taxonomy class IDs do not match class order")
    summary = taxonomy.get("summary")
    if (
        not isinstance(summary, dict)
        or summary.get("taxonomy_scope_frozen") is not True
        or summary.get("training_dataset_ready") is not False
    ):
        raise ValueError("Stage-B taxonomy decision has an invalid gate status")
    read_only = taxonomy.get("read_only")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0 for key in _DATASET_READ_ONLY_KEYS
    ):
        raise ValueError("Stage-B taxonomy decision lacks its read-only guarantee")
    upstream = taxonomy.get("upstream_evidence", {}).get("pothole_mix_audit_report")
    if not isinstance(upstream, dict) or upstream.get("sha256") != _sha256_file(
        audit_path
    ):
        raise ValueError(
            "Stage-B taxonomy audit report SHA-256 differs from current evidence"
        )


def _validated_source_pairs(
    audit: dict[str, Any],
    taxonomy: dict[str, Any],
) -> list[dict[str, Any]]:
    pairs = audit.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Pothole-Mix audit pairs must be a non-empty list")
    scope = taxonomy.get("pothole_mix_scope")
    if not isinstance(scope, dict):
        raise ValueError("Stage-B taxonomy lacks Pothole-Mix scope")
    counts = scope.get("selected_pairs_by_class")
    if not isinstance(counts, dict):
        raise ValueError("Stage-B taxonomy lacks Pothole-Mix class counts")
    observed = Counter(
        pair.get("canonical_class") for pair in pairs if isinstance(pair, dict)
    )
    if dict(observed) != counts:
        raise ValueError(
            "Stage-B taxonomy Pothole-Mix counts differ from the source audit"
        )
    selected = [
        pair
        for pair in pairs
        if isinstance(pair, dict) and pair.get("canonical_class") in FINAL_CLASS_ORDER
    ]
    expected_cracks = sum(int(counts[class_name]) for class_name in FINAL_CLASS_ORDER)
    if (
        len(selected) != expected_cracks
        or scope.get("remaining_selected_crack_pairs") != expected_cracks
        or scope.get("excluded_selected_pothole_pairs") != counts[POTHOLE_CLASS]
    ):
        raise ValueError("Stage-B taxonomy Pothole-Mix scope is inconsistent")
    selected.sort(
        key=lambda pair: (
            FINAL_CLASS_ORDER.index(pair["canonical_class"]),
            pair["canonical_stem"].casefold(),
            pair["image_member"],
        )
    )
    return selected


def _compare_pair(
    archive: zipfile.ZipFile,
    pair: dict[str, Any],
    *,
    min_area: float,
    current_merge_gap_px: int,
) -> dict[str, Any]:
    image_bytes = archive.read(pair["image_member"])
    mask_bytes = archive.read(pair["mask_member"])
    if hashlib.sha256(image_bytes).hexdigest() != pair["image"]["sha256"]:
        raise ValueError(f"Image member SHA-256 differs: {pair['image_member']}")
    if hashlib.sha256(mask_bytes).hexdigest() != pair["mask"]["sha256"]:
        raise ValueError(f"Mask member SHA-256 differs: {pair['mask_member']}")
    image = _decode(image_bytes, label=pair["image_member"])
    mask_bgr = _decode(mask_bytes, label=pair["mask_member"])
    if image.shape[:2] != mask_bgr.shape[:2]:
        raise ValueError(f"Image-mask dimensions differ: {pair['canonical_stem']}")
    background = np.asarray(pair["mask"]["background_bgr"], dtype=np.uint8)
    raw = np.any(mask_bgr != background, axis=-1).astype(np.uint8)
    raw_components = _component_count(raw)
    expected_components = pair["mask"]["foreground"]["components_8_connected"]
    if raw_components != expected_components:
        raise ValueError(
            f"Raw component count differs from audit: {pair['canonical_stem']}"
        )
    without_polygons = _extract_polygons_from_mask(
        mask_bgr,
        min_area=min_area,
        merge_gap_px=1,
    )
    current_polygons = _extract_polygons_from_mask(
        mask_bgr,
        min_area=min_area,
        merge_gap_px=current_merge_gap_px,
    )
    mask_shape = (int(mask_bgr.shape[0]), int(mask_bgr.shape[1]))
    without_mask = _rasterize(mask_shape, without_polygons)
    current_mask = _rasterize(mask_shape, current_polygons)
    without_metrics = _conversion_metrics(
        raw,
        without_mask,
        instances=len(without_polygons),
    )
    current_metrics = _conversion_metrics(
        raw,
        current_mask,
        instances=len(current_polygons),
    )
    instance_delta = int(current_metrics["instances"]) - int(
        without_metrics["instances"]
    )
    dilation_added = int(np.count_nonzero((current_mask > 0) & (without_mask == 0)))
    dilation_removed = int(np.count_nonzero((without_mask > 0) & (current_mask == 0)))
    flags = _comparison_flags(
        raw_components=raw_components,
        without_metrics=without_metrics,
        current_metrics=current_metrics,
        instance_delta=instance_delta,
        dilation_added=dilation_added,
    )
    return {
        "source_class_folder": pair["source_class_folder"],
        "canonical_class": pair["canonical_class"],
        "canonical_stem": pair["canonical_stem"],
        "pairing": pair["pairing"],
        "image_member": pair["image_member"],
        "mask_member": pair["mask_member"],
        "image_sha256": pair["image"]["sha256"],
        "mask_sha256": pair["mask"]["sha256"],
        "parameters": {
            "min_area": float(min_area),
            "without_dilation_merge_gap_px": 1,
            "current_merge_gap_px": current_merge_gap_px,
        },
        "raw": {
            "background_bgr": list(pair["mask"]["background_bgr"]),
            "pixels": int(np.count_nonzero(raw)),
            "components_8_connected": raw_components,
        },
        "without_dilation": without_metrics,
        "current_conversion": current_metrics,
        "comparison": {
            "instance_delta_from_dilation": instance_delta,
            "dilation_added_pixels": dilation_added,
            "dilation_removed_pixels": dilation_removed,
            "flags": flags,
        },
    }


def _decode(data: bytes, *, label: str) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError(f"Unreadable ZIP member: {label}")
    return decoded


def _component_count(foreground: np.ndarray) -> int:
    count, _ = cv2.connectedComponents(foreground, connectivity=8)
    return int(count - 1)


def _rasterize(
    shape: tuple[int, int],
    polygons: list[dict[str, Any]],
) -> np.ndarray:
    output = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(
            polygon["segmentation"],
            dtype=np.float32,
        ).reshape(-1, 2)
        cv2.fillPoly(output, [np.rint(points).astype(np.int32)], 1)
    return output


def _conversion_metrics(
    raw: np.ndarray,
    converted: np.ndarray,
    *,
    instances: int,
) -> dict[str, int | float]:
    raw_bool = raw > 0
    converted_bool = converted > 0
    raw_pixels = int(np.count_nonzero(raw_bool))
    converted_pixels = int(np.count_nonzero(converted_bool))
    intersection = int(np.count_nonzero(raw_bool & converted_bool))
    union = int(np.count_nonzero(raw_bool | converted_bool))
    added = int(np.count_nonzero(converted_bool & ~raw_bool))
    dropped = int(np.count_nonzero(raw_bool & ~converted_bool))
    return {
        "instances": instances,
        "pixels": converted_pixels,
        "intersection_pixels": intersection,
        "added_pixels": added,
        "dropped_raw_pixels": dropped,
        "raw_pixel_recall": intersection / raw_pixels if raw_pixels else 0.0,
        "area_ratio_to_raw": converted_pixels / raw_pixels if raw_pixels else 0.0,
        "iou_with_raw": intersection / union if union else 0.0,
    }


def _comparison_flags(
    *,
    raw_components: int,
    without_metrics: dict[str, int | float],
    current_metrics: dict[str, int | float],
    instance_delta: int,
    dilation_added: int,
) -> list[str]:
    flags: list[str] = []
    if raw_components > QUERY_CAPACITY:
        flags.append("raw_components_over_query_capacity")
    if int(current_metrics["instances"]) > QUERY_CAPACITY:
        flags.append("current_instances_over_query_capacity")
    if int(without_metrics["instances"]) == 0:
        flags.append("no_dilation_conversion_empty")
    if int(current_metrics["instances"]) == 0:
        flags.append("current_conversion_empty")
    if instance_delta != 0:
        flags.append("dilation_changed_instance_count")
    if dilation_added > 0:
        flags.append("dilation_added_pixels")
    if int(current_metrics["dropped_raw_pixels"]) > 0:
        flags.append("current_conversion_dropped_raw_pixels")
    return flags


def _build_report(
    *,
    archive_source: Path,
    archive_sha256: str,
    audit_path: Path,
    taxonomy_path: Path,
    taxonomy: dict[str, Any],
    compared: list[dict[str, Any]],
    min_area: float,
    current_merge_gap_px: int,
) -> dict[str, Any]:
    classes = [_class_summary(class_name, compared) for class_name in FINAL_CLASS_ORDER]
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "source_archive": {
            "path": str(archive_source),
            "sha256": archive_sha256,
            "bytes": archive_source.stat().st_size,
        },
        "upstream_evidence": {
            "pothole_mix_audit_report": _evidence_file(audit_path),
            "stage_b_taxonomy_decision": _evidence_file(taxonomy_path),
        },
        "taxonomy": {
            "class_order": list(FINAL_CLASS_ORDER),
            "class_ids": dict(taxonomy["final_taxonomy"]["class_ids"]),
        },
        "parameters": {
            "min_area": float(min_area),
            "without_dilation_merge_gap_px": 1,
            "current_merge_gap_px": current_merge_gap_px,
            "query_capacity": QUERY_CAPACITY,
            "comparison_scope": "selected_source_pairs_not_current_split_polygons",
        },
        "summary": {
            "comparison_completed": True,
            "excluded_pothole_pairs": taxonomy["pothole_mix_scope"][
                "excluded_selected_pothole_pairs"
            ],
            "instance_definition_frozen": False,
            "pairs": len(compared),
            "training_dataset_ready": False,
        },
        "classes": classes,
        "pairs": compared,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
        },
    }


def _class_summary(
    class_name: str,
    compared: list[dict[str, Any]],
) -> dict[str, Any]:
    selected = [pair for pair in compared if pair["canonical_class"] == class_name]
    return {
        "canonical_class": class_name,
        "pairs": len(selected),
        "raw_components_over_100": sum(
            pair["raw"]["components_8_connected"] > QUERY_CAPACITY for pair in selected
        ),
        "current_instances_over_100": sum(
            pair["current_conversion"]["instances"] > QUERY_CAPACITY
            for pair in selected
        ),
        "current_empty": sum(
            pair["current_conversion"]["instances"] == 0 for pair in selected
        ),
        "dilation_changed_instance_count": sum(
            pair["comparison"]["instance_delta_from_dilation"] != 0 for pair in selected
        ),
        "raw_components": _distribution(
            pair["raw"]["components_8_connected"] for pair in selected
        ),
        "without_dilation_instances": _distribution(
            pair["without_dilation"]["instances"] for pair in selected
        ),
        "current_instances": _distribution(
            pair["current_conversion"]["instances"] for pair in selected
        ),
        "current_area_ratio_to_raw": _distribution(
            pair["current_conversion"]["area_ratio_to_raw"] for pair in selected
        ),
        "current_iou_with_raw": _distribution(
            pair["current_conversion"]["iou_with_raw"] for pair in selected
        ),
    }


def _distribution(values: Iterable[int | float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("Conversion comparison class has no pairs")
    return {
        "min": float(array.min()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def _select_review_pairs(
    compared: list[dict[str, Any]],
    *,
    samples_per_class: int,
    seed: int,
) -> list[tuple[dict[str, Any], str]]:
    selected: list[tuple[dict[str, Any], str]] = []
    for class_name in FINAL_CLASS_ORDER:
        available = [pair for pair in compared if pair["canonical_class"] == class_name]
        choices: list[tuple[dict[str, Any], str]] = []
        criteria = (
            (
                "maximum_raw_components",
                lambda pair: pair["raw"]["components_8_connected"],
                True,
            ),
            (
                "maximum_area_inflation",
                lambda pair: pair["current_conversion"]["area_ratio_to_raw"],
                True,
            ),
            (
                "minimum_raw_iou",
                lambda pair: pair["current_conversion"]["iou_with_raw"],
                False,
            ),
            (
                "maximum_instance_change",
                lambda pair: abs(pair["comparison"]["instance_delta_from_dilation"]),
                True,
            ),
        )
        seen: set[tuple[str, str]] = set()
        for kind, key, reverse in criteria:
            ranked = sorted(
                available,
                key=lambda pair: (
                    -float(key(pair)) if reverse else float(key(pair)),
                    _stable_digest(pair, seed=seed),
                ),
            )
            for pair in ranked:
                identity = (pair["canonical_stem"], pair["image_member"])
                if identity not in seen:
                    seen.add(identity)
                    choices.append((pair, kind))
                    break
            if len(choices) >= samples_per_class:
                break
        if len(choices) < samples_per_class:
            for pair in sorted(
                available,
                key=lambda item: _stable_digest(item, seed=seed),
            ):
                identity = (pair["canonical_stem"], pair["image_member"])
                if identity in seen:
                    continue
                seen.add(identity)
                choices.append((pair, "deterministic_fill"))
                if len(choices) >= samples_per_class:
                    break
        selected.extend(choices)
    return selected


def _stable_digest(pair: dict[str, Any], *, seed: int) -> str:
    return hashlib.sha256(
        (
            f"{seed}|{pair['canonical_class']}|{pair['canonical_stem']}|"
            f"{pair['image_member']}|{pair['mask_member']}"
        ).encode("utf-8")
    ).hexdigest()


def _evidence_file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha256_file(path)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
