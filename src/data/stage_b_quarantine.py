"""Read-only R3 disposition planning for the frozen Stage-B COCO splits."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.data.stage_b_quarantine_artifacts import publish_quarantine_manifest

SCHEMA_VERSION = "1.0"
DEFAULT_SPLITS = ("train", "val", "test")

KAGGLE_SOURCE = "kaggle_road_damage_rome_sacrofano"
POTHOLE_MIX_SOURCE = "pothole_mix_manually_classified"
RDD_SOURCE = "rdd_dataset_11_v2"
KNOWN_SOURCES = frozenset((KAGGLE_SOURCE, POTHOLE_MIX_SOURCE, RDD_SOURCE))

RECTANGLE_CODES = frozenset(("exact_bbox_rectangle", "near_bbox_rectangle"))
INVALID_GEOMETRY_CODES = frozenset(
    (
        "empty_segmentation",
        "invalid_bbox",
        "invalid_polygon_structure",
        "non_finite_coordinate",
        "non_numeric_coordinate",
        "odd_coordinate_count",
        "out_of_frame_coordinate",
        "rle_segmentation",
        "self_intersecting_polygon",
        "too_few_vertices",
        "unsupported_segmentation",
        "zero_area_polygon",
    )
)
INVALID_POLYGON_CODES = INVALID_GEOMETRY_CODES.difference(
    (
        "empty_segmentation",
        "invalid_bbox",
        "rle_segmentation",
        "unsupported_segmentation",
    )
)


def build_stage_b_quarantine_manifest(
    *,
    splits_dir: str | Path,
    audit_report_path: str | Path,
    provenance_report_path: str | Path,
    output_dir: str | Path,
    split_names: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Classify annotations and publish R3 evidence without changing the dataset."""

    root = Path(splits_dir).resolve()
    destination = Path(output_dir).resolve()
    requested_names = _validate_destination(root, destination, split_names)
    audit_path = Path(audit_report_path).resolve()
    provenance_path = Path(provenance_report_path).resolve()
    audit = _load_report(
        audit_path,
        expected_mode=None,
        report_name="R1 audit",
    )
    provenance = _load_report(
        provenance_path,
        expected_mode="read_only_provenance_reconstruction",
        report_name="R2 provenance",
    )
    _validate_audit_contract(audit)

    audit_inputs = _normalize_evidence_inputs(audit, report_name="R1 audit")
    provenance_inputs = _normalize_evidence_inputs(
        provenance,
        report_name="R2 provenance",
    )
    if audit_inputs != provenance_inputs:
        raise ValueError("R1 and R2 split evidence differs")

    evidence_names = tuple(item["split"] for item in audit_inputs)
    names = requested_names or evidence_names
    current_records, current_inputs = _load_current_annotations(root, names)
    if evidence_names != names:
        raise ValueError(
            "R1/R2 split names or order differ from the requested split contract"
        )
    _validate_current_inputs(current_inputs, audit_inputs)

    provenance_index = _index_provenance_annotations(
        provenance.get("annotations"),
        current_records=current_records,
    )
    audit_index = _index_audit_findings(
        audit.get("suspicious_annotations"),
        current_records=current_records,
    )
    _validate_audit_finding_coverage(
        audit,
        audit_index,
        expected_annotation_count=len(current_records),
    )
    image_findings = _index_image_findings(
        audit.get("suspicious_images"),
        current_records=current_records,
    )

    decisions = [
        _classify_annotation(
            current,
            provenance=provenance_index[(current["split"], current["annotation_id"])],
            audit_finding=audit_index.get(
                (current["split"], current["annotation_id"])
            ),
            image_finding=image_findings.get(
                (current["split"], current["image_id"])
            ),
        )
        for current in current_records
    ]
    summary = _build_summary(decisions)
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "read_only_quarantine_dry_run",
        "policy": {
            "precedence": [
                "unresolved_or_unknown_provenance",
                "kaggle_source_rejection",
                "pothole_mix_instance_definition_quarantine",
                "rdd_rectangle_quarantine",
                "rdd_invalid_geometry_quarantine",
                "rdd_non_rectangular_human_review_quarantine",
            ],
            "automatic_retention_enabled": False,
            "known_sources": sorted(KNOWN_SOURCES),
            "rectangle_codes": sorted(RECTANGLE_CODES),
            "invalid_geometry_codes": sorted(INVALID_GEOMETRY_CODES),
        },
        "inputs": current_inputs,
        "upstream_evidence": {
            "r1_audit": _evidence_file(audit_path),
            "r2_provenance": _evidence_file(provenance_path),
            "r2_formal_exit_gate_passed": _r2_gate_passed(provenance),
            "r2_metadata_gap_acknowledged": _r2_metadata_incomplete(provenance),
        },
        "summary": summary,
        "breakdowns": _build_breakdowns(decisions),
        "decisions": decisions,
        "read_only": {
            "annotations_deleted": 0,
            "annotations_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_deleted": 0,
            "images_moved": 0,
        },
    }
    publish_quarantine_manifest(destination, report)
    return report


def _validate_destination(
    root: Path,
    destination: Path,
    split_names: Iterable[str] | None,
) -> tuple[str, ...] | None:
    if not root.is_dir():
        raise FileNotFoundError(f"Split dataset directory does not exist: {root}")
    if destination == root or destination.is_relative_to(root):
        raise ValueError(
            f"Quarantine output directory must not be inside the dataset: {destination}"
        )
    if destination.exists():
        raise FileExistsError(
            f"Quarantine output directory already exists; choose a new path: "
            f"{destination}"
        )
    if split_names is None:
        return None
    names = tuple(str(name).strip() for name in split_names)
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("split_names must contain unique non-empty names")
    return names


def _load_report(
    path: Path,
    *,
    expected_mode: str | None,
    report_name: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{report_name} does not exist: {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{report_name} is not valid JSON: {path}") from exc
    if not isinstance(report, dict):
        raise ValueError(f"{report_name} must contain a JSON object")
    if report.get("schema_version") != "1.0":
        raise ValueError(
            f"{report_name} schema_version must be '1.0', observed "
            f"{report.get('schema_version')!r}"
        )
    if expected_mode is not None and report.get("mode") != expected_mode:
        raise ValueError(
            f"{report_name} mode must be {expected_mode!r}, observed "
            f"{report.get('mode')!r}"
        )
    return report


def _validate_audit_contract(audit: dict[str, Any]) -> None:
    read_only = audit.get("read_only")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0
        for key in (
            "annotations_rewritten",
            "annotations_deleted",
            "images_rewritten",
            "images_deleted",
        )
    ):
        raise ValueError("R1 audit does not carry the expected read-only guarantee")


def _normalize_evidence_inputs(
    report: dict[str, Any],
    *,
    report_name: str,
) -> tuple[dict[str, Any], ...]:
    raw_inputs = report.get("inputs")
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ValueError(f"{report_name} inputs must be a non-empty list")
    normalized = []
    seen: set[str] = set()
    for raw in raw_inputs:
        if not isinstance(raw, dict):
            raise ValueError(f"{report_name} input records must be objects")
        split = raw.get("split")
        if not isinstance(split, str) or not split or split in seen:
            raise ValueError(f"{report_name} split inputs must be unique names")
        seen.add(split)
        path = raw.get("path")
        sha256 = raw.get("sha256")
        images = raw.get("images", raw.get("image_count"))
        annotations = raw.get("annotations", raw.get("annotation_count"))
        if (
            not isinstance(path, str)
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or not isinstance(images, int)
            or images < 0
            or not isinstance(annotations, int)
            or annotations < 0
        ):
            raise ValueError(f"{report_name} has an invalid input record for {split}")
        normalized.append(
            {
                "split": split,
                "path": path.replace("\\", "/"),
                "sha256": sha256.lower(),
                "images": images,
                "annotations": annotations,
            }
        )
    return tuple(normalized)


def _load_current_annotations(
    root: Path,
    split_names: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for split in split_names:
        path = root / split / "annotations.json"
        if not path.is_file():
            raise FileNotFoundError(f"Current split annotation file is missing: {path}")
        try:
            coco = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Current split is not valid JSON: {path}") from exc
        if not isinstance(coco, dict):
            raise ValueError(f"Current split must contain a COCO object: {path}")
        images = _index_unique(coco.get("images"), label=f"{split} images")
        annotations = _index_unique(
            coco.get("annotations"),
            label=f"{split} annotations",
        )
        categories = _index_unique(
            coco.get("categories"),
            label=f"{split} categories",
        )
        for annotation_id, annotation in annotations.items():
            image_id = annotation.get("image_id")
            category_id = annotation.get("category_id")
            if image_id not in images:
                raise ValueError(
                    f"Current annotation {annotation_id!r} references unknown image"
                )
            if category_id not in categories:
                raise ValueError(
                    f"Current annotation {annotation_id!r} references unknown category"
                )
            records.append(
                {
                    "split": split,
                    "annotation_id": annotation_id,
                    "image_id": image_id,
                    "file_name": str(images[image_id].get("file_name", "")),
                    "category_id": category_id,
                    "category_name": str(categories[category_id].get("name", "")),
                }
            )
        inputs.append(
            {
                "split": split,
                "path": f"{split}/annotations.json",
                "sha256": _sha256_file(path),
                "images": len(images),
                "annotations": len(annotations),
            }
        )
    return records, inputs


def _index_unique(raw: Any, *, label: str) -> dict[Any, dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a list")
    indexed: dict[Any, dict[str, Any]] = {}
    for record in raw:
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError(f"{label} must contain objects with IDs")
        record_id = record["id"]
        if record_id in indexed:
            raise ValueError(f"{label} contains duplicate ID {record_id!r}")
        indexed[record_id] = record
    return indexed


def _validate_current_inputs(
    current: list[dict[str, Any]],
    evidence: tuple[dict[str, Any], ...],
) -> None:
    if len(current) != len(evidence):
        raise ValueError("Current split count differs from R1/R2 evidence")
    for observed, expected in zip(current, evidence, strict=True):
        if observed["split"] != expected["split"]:
            raise ValueError("Current split order differs from R1/R2 evidence")
        if observed["path"] != expected["path"]:
            raise ValueError(
                f"Current split path differs for {observed['split']}: "
                f"{observed['path']} != {expected['path']}"
            )
        if observed["sha256"] != expected["sha256"]:
            raise ValueError(
                f"{observed['split']} current split SHA-256 differs from R1/R2 "
                "evidence"
            )
        if (
            observed["images"] != expected["images"]
            or observed["annotations"] != expected["annotations"]
        ):
            raise ValueError(
                f"{observed['split']} current split counts differ from R1/R2 evidence"
            )


def _index_provenance_annotations(
    raw: Any,
    *,
    current_records: list[dict[str, Any]],
) -> dict[tuple[str, Any], dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("R2 annotations must be a list")
    indexed: dict[tuple[str, Any], dict[str, Any]] = {}
    for record in raw:
        if not isinstance(record, dict):
            raise ValueError("R2 annotation records must be objects")
        key = (record.get("split"), record.get("annotation_id"))
        if key in indexed:
            raise ValueError(f"duplicate R2 annotation key: {key!r}")
        indexed[key] = record
    current_index = {
        (item["split"], item["annotation_id"]): item for item in current_records
    }
    if indexed.keys() != current_index.keys():
        raise ValueError("R2 annotation keys do not match current COCO annotations")
    for key, record in indexed.items():
        current = current_index[key]
        _validate_identity(record, current, label="R2 annotation")
    return indexed


def _index_audit_findings(
    raw: Any,
    *,
    current_records: list[dict[str, Any]],
) -> dict[tuple[str, Any], dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("R1 suspicious_annotations must be a list")
    current_index = {
        (item["split"], item["annotation_id"]): item for item in current_records
    }
    indexed: dict[tuple[str, Any], dict[str, Any]] = {}
    for finding in raw:
        if not isinstance(finding, dict):
            raise ValueError("R1 annotation findings must be objects")
        key = (finding.get("split"), finding.get("annotation_id"))
        if key in indexed:
            raise ValueError(f"duplicate R1 annotation finding: {key!r}")
        current = current_index.get(key)
        if current is None:
            raise ValueError(f"R1 finding references unknown annotation: {key!r}")
        _validate_identity(finding, current, label="R1 finding")
        codes = finding.get("codes")
        if not isinstance(codes, list) or any(
            not isinstance(code, str) for code in codes
        ):
            raise ValueError(f"R1 finding codes must be strings for {key!r}")
        indexed[key] = finding
    return indexed


def _validate_audit_finding_coverage(
    audit: dict[str, Any],
    findings: dict[tuple[str, Any], dict[str, Any]],
    *,
    expected_annotation_count: int,
) -> None:
    """Ensure geometry totals cannot claim findings omitted from the R1 list."""

    totals = audit.get("totals")
    if not isinstance(totals, dict):
        raise ValueError("R1 audit totals must be an object")
    if totals.get("annotations") != expected_annotation_count:
        raise ValueError(
            "R1 audit annotation total does not match current COCO annotations"
        )
    code_to_total = {
        "empty_segmentation": "empty_segmentations",
        "exact_bbox_rectangle": "exact_bbox_rectangles",
        "four_vertex_polygon": "four_vertex_annotations",
        "invalid_bbox": "invalid_bbox_annotations",
        "low_bbox_coverage": "low_coverage_annotations",
        "multipart_segmentation": "multipart_annotations",
        "near_bbox_rectangle": "near_bbox_rectangles",
        "rle_segmentation": "rle_annotations",
        "unsupported_segmentation": "unsupported_segmentations",
    }
    codes_by_finding = [set(item["codes"]) for item in findings.values()]
    for code, total_key in code_to_total.items():
        expected = totals.get(total_key)
        if not isinstance(expected, int) or expected < 0:
            raise ValueError(f"R1 audit total {total_key!r} is missing or invalid")
        observed = sum(code in codes for codes in codes_by_finding)
        if observed != expected:
            raise ValueError(
                f"R1 audit findings do not account for {total_key}: "
                f"{observed} findings != {expected} total"
            )
    expected_invalid = totals.get("invalid_polygon_annotations")
    if not isinstance(expected_invalid, int) or expected_invalid < 0:
        raise ValueError(
            "R1 audit total 'invalid_polygon_annotations' is missing or invalid"
        )
    observed_invalid = sum(
        bool(codes.intersection(INVALID_POLYGON_CODES))
        for codes in codes_by_finding
    )
    if observed_invalid != expected_invalid:
        raise ValueError(
            "R1 audit findings do not account for invalid_polygon_annotations: "
            f"{observed_invalid} findings != {expected_invalid} total"
        )


def _validate_identity(
    record: dict[str, Any],
    current: dict[str, Any],
    *,
    label: str,
) -> None:
    for field in ("image_id", "category_id", "category_name"):
        if record.get(field) != current[field]:
            raise ValueError(
                f"{label} identity differs for "
                f"{(current['split'], current['annotation_id'])!r}: {field}"
            )


def _index_image_findings(
    raw: Any,
    *,
    current_records: list[dict[str, Any]],
) -> dict[tuple[str, Any], dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("R1 suspicious_images must be a list")
    known_images = {
        (item["split"], item["image_id"]): item["file_name"]
        for item in current_records
    }
    indexed: dict[tuple[str, Any], dict[str, Any]] = {}
    for finding in raw:
        if not isinstance(finding, dict):
            raise ValueError("R1 image findings must be objects")
        key = (finding.get("split"), finding.get("image_id"))
        if key in indexed:
            raise ValueError(f"duplicate R1 image finding: {key!r}")
        if key not in known_images:
            # Zero-instance images legitimately have no annotation to classify.
            continue
        codes = finding.get("codes")
        if not isinstance(codes, list) or any(
            not isinstance(code, str) for code in codes
        ):
            raise ValueError(f"R1 image finding codes must be strings for {key!r}")
        indexed[key] = finding
    return indexed


def _classify_annotation(
    current: dict[str, Any],
    *,
    provenance: dict[str, Any],
    audit_finding: dict[str, Any] | None,
    image_finding: dict[str, Any] | None,
) -> dict[str, Any]:
    source_record = provenance.get("source")
    source = (
        source_record.get("dataset")
        if isinstance(source_record, dict)
        else None
    )
    geometry_flags = list(audit_finding.get("codes", [])) if audit_finding else []
    image_flags = list(image_finding.get("codes", [])) if image_finding else []
    evidence_flags = list(dict.fromkeys(geometry_flags))
    if "over_query_capacity" in image_flags:
        evidence_flags.append("image_over_query_capacity")

    if provenance.get("status") != "resolved" or source not in KNOWN_SOURCES:
        disposition = "quarantined"
        reason = "unresolved_or_unknown_provenance"
    elif source == KAGGLE_SOURCE:
        disposition = "rejected"
        reason = "kaggle_box_derived_annotation_not_instance_mask"
    elif source == POTHOLE_MIX_SOURCE:
        disposition = "quarantined"
        reason = "pothole_mix_instance_definition_not_frozen"
    elif RECTANGLE_CODES.intersection(geometry_flags):
        disposition = "quarantined"
        reason = "rdd_rectangle_like_mask"
    elif INVALID_GEOMETRY_CODES.intersection(geometry_flags):
        disposition = "quarantined"
        reason = "invalid_geometry"
    else:
        disposition = "quarantined"
        reason = "rdd_non_rectangular_pending_human_review"

    source_label = (
        source if isinstance(source, str) and source else "unresolved_or_unknown"
    )
    return {
        **current,
        "source_dataset": source_label,
        "provenance_status": provenance.get("status"),
        "provenance_confidence": provenance.get("confidence"),
        "disposition": disposition,
        "reasons": [reason],
        "geometry_flags": geometry_flags,
        "image_flags": image_flags,
        "evidence_flags": evidence_flags,
    }


def _build_summary(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(item["disposition"] for item in decisions)
    classified = sum(counts.values()) == len(decisions) and all(
        item["reasons"] for item in decisions
    )
    return {
        "annotations_total": len(decisions),
        "classification_complete": classified,
        "human_review_required": True,
        "quarantined": counts["quarantined"],
        "rejected": counts["rejected"],
        "retained": counts["retained"],
        "r3_exit_gate_passed": classified,
        "training_dataset_ready": False,
    }


def _build_breakdowns(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    by_class: dict[str, Counter[str]] = defaultdict(Counter)
    by_source_and_class: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    by_reason: Counter[str] = Counter()
    for item in decisions:
        disposition = item["disposition"]
        source = item["source_dataset"]
        category = item["category_name"]
        by_source[source][disposition] += 1
        by_class[category][disposition] += 1
        by_source_and_class[(source, category)][disposition] += 1
        by_reason[item["reasons"][0]] += 1
    return {
        "by_source": {
            key: _disposition_counts(value)
            for key, value in sorted(by_source.items())
        },
        "by_class": {
            key: _disposition_counts(value)
            for key, value in sorted(by_class.items())
        },
        "by_source_and_class": [
            {
                "source_dataset": source,
                "category_name": category,
                **_disposition_counts(counts),
            }
            for (source, category), counts in sorted(by_source_and_class.items())
        ],
        "by_reason": dict(sorted(by_reason.items())),
    }


def _disposition_counts(counts: Counter[str]) -> dict[str, int]:
    return {
        "quarantined": counts["quarantined"],
        "rejected": counts["rejected"],
        "retained": counts["retained"],
    }


def _r2_gate_passed(provenance: dict[str, Any]) -> bool:
    exit_gate = provenance.get("exit_gate")
    if isinstance(exit_gate, dict) and isinstance(exit_gate.get("passed"), bool):
        return exit_gate["passed"]
    summary = provenance.get("summary")
    return bool(
        isinstance(summary, dict) and summary.get("r2_exit_gate_passed") is True
    )


def _r2_metadata_incomplete(provenance: dict[str, Any]) -> bool:
    exit_gate = provenance.get("exit_gate")
    return bool(
        isinstance(exit_gate, dict)
        and exit_gate.get("source_metadata_complete") is False
    )


def _evidence_file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha256_file(path)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
