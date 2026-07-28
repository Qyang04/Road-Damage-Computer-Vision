"""Record the accepted Pothole-Mix crack conversion policy without changing data."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from src.data.pothole_mix_conversion_decision_artifacts import (
    publish_pothole_mix_conversion_decision,
)

SCHEMA_VERSION = "1.0"
MODE = "read_only_pothole_mix_conversion_policy_decision"
COMPARISON_MODE = "read_only_pothole_mix_crack_conversion_comparison"
GALLERY_MODE = "pothole_mix_crack_conversion_comparison_gallery"
FINAL_CLASS_ORDER = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)
MIN_AREA = 64.0
CURRENT_MERGE_GAP_PX = 7
QUERY_CAPACITY = 100
OVER_CAPACITY_REASON = "current_instances_exceed_query_capacity"
DROPPED_PIXELS_FLAG = "current_conversion_dropped_raw_pixels"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_COMPARISON_READ_ONLY = (
    "archive_members_extracted",
    "archive_members_rewritten",
    "dataset_outputs_written",
    "images_modified",
    "masks_modified",
)


def record_pothole_mix_conversion_decision(
    *,
    comparison_report_path: str | Path,
    comparison_manifest_path: str | Path,
    comparison_review_archive_path: str | Path,
    comparison_review_archive_sha256: str,
    accept_current_seven_pixel_conversion: bool,
    accept_proxy_instance_rule: bool,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Freeze the reviewed proxy-instance rule against exact comparison evidence."""

    report_path = Path(comparison_report_path).resolve()
    manifest_path = Path(comparison_manifest_path).resolve()
    archive_path = Path(comparison_review_archive_path).resolve()
    destination = Path(output_dir).resolve()
    archive_sha256 = _validate_request(
        destination=destination,
        archive_sha256=comparison_review_archive_sha256,
        accept_conversion=accept_current_seven_pixel_conversion,
        accept_proxy=accept_proxy_instance_rule,
    )
    comparison = _load_json(
        report_path,
        expected_mode=COMPARISON_MODE,
        label="conversion comparison report",
    )
    manifest = _load_json(
        manifest_path,
        expected_mode=GALLERY_MODE,
        label="conversion comparison manifest",
    )
    pairs = _validate_comparison(comparison)
    _validate_manifest(
        manifest,
        manifest_path=manifest_path,
        report_path=report_path,
    )
    _validate_review_archive(
        archive_path,
        expected_sha256=archive_sha256,
        report_path=report_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )

    pair_decisions = [_decide_pair(pair) for pair in pairs]
    result = {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "upstream_evidence": {
            "comparison_report": _evidence_file(report_path),
            "comparison_manifest": _evidence_file(manifest_path),
            "comparison_review_archive": {
                "path": str(archive_path),
                "sha256": archive_sha256,
            },
        },
        "decision_basis": {
            "kind": "explicit_user_reviewed_methodology_decision",
            "comparison_gallery_reviewed": True,
            "current_seven_pixel_conversion_accepted": True,
            "proxy_instance_rule_accepted": True,
        },
        "taxonomy": {
            "class_order": list(FINAL_CLASS_ORDER),
            "class_ids": {
                class_name: index
                for index, class_name in enumerate(FINAL_CLASS_ORDER)
            },
        },
        "conversion_policy": {
            "accepted": True,
            "background_rule": "most_common_mask_colour",
            "contour_retrieval": "external_only",
            "current_merge_gap_px": CURRENT_MERGE_GAP_PX,
            "instance_definition": (
                "each external contour after seven-pixel elliptical dilation and "
                "minimum-area filtering is one proxy instance"
            ),
            "instance_identity": "proxy_not_human_annotated",
            "min_area": MIN_AREA,
            "raw_mask_semantics": "binary_class_mask_without_instance_identity",
        },
        "capacity_policy": {
            "candidate_condition": (
                "current_conversion.instances <= query_capacity"
            ),
            "quarantine_condition": (
                "current_conversion.instances > query_capacity"
            ),
            "query_capacity": QUERY_CAPACITY,
        },
        "summary": _build_summary(pair_decisions),
        "breakdown_by_class": _build_class_breakdown(pair_decisions),
        "pair_decisions": pair_decisions,
        "remaining_gates": [
            "build a new versioned candidate dataset outside data/splits",
            "recover and verify source-aware split provenance",
            "verify class support and full candidate-mask quality",
            "pass a controlled overfit before fresh model training",
        ],
        "read_only": {
            "archive_members_extracted": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
            "split_files_modified": 0,
        },
    }
    publish_pothole_mix_conversion_decision(destination, result)
    return result


def _validate_request(
    *,
    destination: Path,
    archive_sha256: str,
    accept_conversion: bool,
    accept_proxy: bool,
) -> str:
    if destination.exists():
        raise FileExistsError(
            f"Conversion-policy output directory already exists: {destination}"
        )
    if accept_conversion is not True:
        raise ValueError(
            "the current seven-pixel conversion must be explicitly accepted"
        )
    if accept_proxy is not True:
        raise ValueError("the proxy-instance rule must be explicitly accepted")
    normalized = str(archive_sha256).strip()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            "comparison_review_archive_sha256 must contain 64 lowercase "
            "hexadecimal characters"
        )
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


def _validate_comparison(report: dict[str, Any]) -> list[dict[str, Any]]:
    taxonomy = report.get("taxonomy")
    expected_ids = {
        class_name: index for index, class_name in enumerate(FINAL_CLASS_ORDER)
    }
    if (
        not isinstance(taxonomy, dict)
        or tuple(taxonomy.get("class_order", ())) != FINAL_CLASS_ORDER
        or taxonomy.get("class_ids") != expected_ids
    ):
        raise ValueError("comparison taxonomy does not match the frozen scope")
    parameters = report.get("parameters")
    if not isinstance(parameters, dict) or parameters != {
        "min_area": MIN_AREA,
        "without_dilation_merge_gap_px": 1,
        "current_merge_gap_px": CURRENT_MERGE_GAP_PX,
        "query_capacity": QUERY_CAPACITY,
        "comparison_scope": "selected_source_pairs_not_current_split_polygons",
    }:
        raise ValueError("comparison parameters do not match the accepted conversion")
    summary = report.get("summary")
    pairs = report.get("pairs")
    if (
        not isinstance(summary, dict)
        or summary.get("comparison_completed") is not True
        or summary.get("instance_definition_frozen") is not False
        or summary.get("training_dataset_ready") is not False
        or not isinstance(pairs, list)
        or not pairs
        or summary.get("pairs") != len(pairs)
    ):
        raise ValueError("comparison report has an invalid gate status")
    read_only = report.get("read_only")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0 for key in _COMPARISON_READ_ONLY
    ):
        raise ValueError("comparison report lacks its read-only guarantee")
    normalized = [_validate_pair(pair) for pair in pairs]
    observed = Counter(pair["canonical_class"] for pair in normalized)
    classes = report.get("classes")
    if (
        not isinstance(classes, list)
        or [item.get("canonical_class") for item in classes if isinstance(item, dict)]
        != list(FINAL_CLASS_ORDER)
        or any(
            not isinstance(item, dict)
            or item.get("pairs") != observed[item.get("canonical_class")]
            for item in classes
        )
    ):
        raise ValueError("comparison per-class counts are inconsistent")
    if any(observed[class_name] == 0 for class_name in FINAL_CLASS_ORDER):
        raise ValueError("comparison lacks at least one frozen crack class")
    return normalized


def _validate_pair(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("comparison pair records must be objects")
    class_name = raw.get("canonical_class")
    stem = raw.get("canonical_stem")
    current = raw.get("current_conversion")
    comparison = raw.get("comparison")
    if (
        class_name not in FINAL_CLASS_ORDER
        or not isinstance(stem, str)
        or not stem
        or not isinstance(raw.get("image_member"), str)
        or not isinstance(raw.get("mask_member"), str)
        or not isinstance(current, dict)
        or not isinstance(comparison, dict)
    ):
        raise ValueError("comparison contains an invalid pair identity")
    instances = current.get("instances")
    dropped = current.get("dropped_raw_pixels")
    flags = comparison.get("flags")
    if (
        not isinstance(instances, int)
        or instances <= 0
        or not isinstance(dropped, int)
        or dropped < 0
        or not isinstance(flags, list)
        or any(not isinstance(flag, str) for flag in flags)
        or len(flags) != len(set(flags))
    ):
        raise ValueError(f"comparison metrics are invalid for {class_name}/{stem}")
    if (instances > QUERY_CAPACITY) != (
        "current_instances_over_query_capacity" in flags
    ):
        raise ValueError(f"comparison capacity flag is inconsistent for {stem}")
    if (dropped > 0) != (DROPPED_PIXELS_FLAG in flags):
        raise ValueError(f"comparison dropped-pixel flag is inconsistent for {stem}")
    return dict(raw)


def _validate_manifest(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    report_path: Path,
) -> None:
    comparison = manifest.get("comparison")
    if (
        not isinstance(comparison, dict)
        or comparison.get("path") != "comparison_report.json"
        or comparison.get("sha256") != _sha256_file(report_path)
    ):
        raise ValueError("comparison manifest comparison report SHA-256 differs")
    samples = manifest.get("samples")
    summary = manifest.get("summary")
    if (
        not isinstance(samples, list)
        or not samples
        or not isinstance(summary, dict)
        or summary.get("classes") != len(FINAL_CLASS_ORDER)
        or summary.get("previews") != len(samples)
        or summary.get("training_dataset_ready") is not False
    ):
        raise ValueError("comparison manifest has an invalid summary")
    root = manifest_path.parent.resolve()
    observed_classes: set[str] = set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("comparison samples must be objects")
        class_name = sample.get("canonical_class")
        preview = sample.get("preview")
        preview_sha256 = sample.get("preview_sha256")
        if (
            class_name not in FINAL_CLASS_ORDER
            or not isinstance(preview, str)
            or not preview
            or not isinstance(preview_sha256, str)
            or _SHA256_PATTERN.fullmatch(preview_sha256) is None
        ):
            raise ValueError("comparison sample evidence is invalid")
        preview_path = (root / preview).resolve()
        if not preview_path.is_relative_to(root):
            raise ValueError(f"comparison preview escapes its directory: {preview}")
        if not preview_path.is_file():
            raise FileNotFoundError(f"comparison preview is missing: {preview_path}")
        if _sha256_file(preview_path) != preview_sha256:
            raise ValueError(f"comparison preview SHA-256 differs: {preview}")
        observed_classes.add(class_name)
    if observed_classes != set(FINAL_CLASS_ORDER):
        raise ValueError("comparison gallery lacks evidence for every crack class")


def _validate_review_archive(
    archive_path: Path,
    *,
    expected_sha256: str,
    report_path: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"comparison review archive does not exist: {archive_path}"
        )
    if _sha256_file(archive_path) != expected_sha256:
        raise ValueError("comparison review archive SHA-256 differs")
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            files = _index_safe_archive_files(archive)
            for relative, local in (
                ("comparison_report.json", report_path),
                ("manifest.json", manifest_path),
            ):
                data = _read_archive_member(archive, files, relative)
                if hashlib.sha256(data).hexdigest() != _sha256_file(local):
                    raise ValueError(
                        f"comparison review archive differs for {relative}"
                    )
            for sample in manifest["samples"]:
                data = _read_archive_member(archive, files, sample["preview"])
                if hashlib.sha256(data).hexdigest() != sample["preview_sha256"]:
                    raise ValueError(
                        "comparison review archive preview SHA-256 differs: "
                        f"{sample['preview']}"
                    )
    except tarfile.TarError as exc:
        raise ValueError(
            f"comparison review archive is invalid: {archive_path}"
        ) from exc


def _index_safe_archive_files(
    archive: tarfile.TarFile,
) -> dict[str, tarfile.TarInfo]:
    files: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        normalized = member.name.replace("\\", "/")
        path = PurePosixPath(normalized)
        if (
            path.is_absolute()
            or ".." in path.parts
            or member.issym()
            or member.islnk()
        ):
            raise ValueError(
                f"comparison review archive contains an unsafe path: {member.name}"
            )
        if member.isfile():
            if normalized in files:
                raise ValueError(
                    "comparison review archive contains a duplicate path: "
                    f"{member.name}"
                )
            files[normalized] = member
    return files


def _read_archive_member(
    archive: tarfile.TarFile,
    files: dict[str, tarfile.TarInfo],
    relative_path: str,
) -> bytes:
    normalized = relative_path.replace("\\", "/").lstrip("/")
    matches = [
        member
        for name, member in files.items()
        if name == normalized or name.endswith(f"/{normalized}")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"comparison review archive must contain exactly one "
            f"{relative_path!r}; observed {len(matches)}"
        )
    handle = archive.extractfile(matches[0])
    if handle is None:
        raise ValueError(f"cannot read archive member: {relative_path}")
    return handle.read()


def _decide_pair(pair: dict[str, Any]) -> dict[str, Any]:
    instances = pair["current_conversion"]["instances"]
    dropped = pair["current_conversion"]["dropped_raw_pixels"]
    over_capacity = instances > QUERY_CAPACITY
    return {
        "canonical_class": pair["canonical_class"],
        "canonical_stem": pair["canonical_stem"],
        "image_member": pair["image_member"],
        "mask_member": pair["mask_member"],
        "current_instances": instances,
        "disposition": "quarantined" if over_capacity else "candidate",
        "reasons": [OVER_CAPACITY_REASON] if over_capacity else [],
        "review_flags": [DROPPED_PIXELS_FLAG] if dropped > 0 else [],
        "comparison_flags": list(pair["comparison"]["flags"]),
    }


def _build_summary(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidate_pairs": sum(
            item["disposition"] == "candidate" for item in decisions
        ),
        "comparison_pairs": len(decisions),
        "conversion_policy_frozen": True,
        "flagged_dropped_raw_pixels": sum(
            DROPPED_PIXELS_FLAG in item["review_flags"] for item in decisions
        ),
        "proxy_instance_definition_frozen": True,
        "quarantined_over_capacity": sum(
            item["disposition"] == "quarantined" for item in decisions
        ),
        "training_dataset_ready": False,
    }


def _build_class_breakdown(
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "canonical_class": class_name,
            "candidate_pairs": sum(
                item["canonical_class"] == class_name
                and item["disposition"] == "candidate"
                for item in decisions
            ),
            "comparison_pairs": sum(
                item["canonical_class"] == class_name for item in decisions
            ),
            "flagged_dropped_raw_pixels": sum(
                item["canonical_class"] == class_name
                and DROPPED_PIXELS_FLAG in item["review_flags"]
                for item in decisions
            ),
            "quarantined_over_capacity": sum(
                item["canonical_class"] == class_name
                and item["disposition"] == "quarantined"
                for item in decisions
            ),
        }
        for class_name in FINAL_CLASS_ORDER
    ]


def _evidence_file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha256_file(path)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
