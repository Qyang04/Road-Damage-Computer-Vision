"""Freeze the corrected Stage-B class scope without changing dataset files."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from src.data.stage_b_taxonomy_decision_artifacts import (
    publish_stage_b_taxonomy_decision,
)

SCHEMA_VERSION = "1.0"
MODE = "read_only_stage_b_taxonomy_decision"
FINAL_CLASS_ORDER = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)
REMOVED_CLASSES = ("Pothole", "Manhole", "Patch")
EXPECTED_CURRENT_CLASSES = frozenset((*FINAL_CLASS_ORDER, *REMOVED_CLASSES))
REMOVAL_REASON = "class_removed_from_final_instance_segmentation_taxonomy"
_DISPOSITIONS = frozenset(("retained", "quarantined", "rejected"))
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_DATASET_READ_ONLY_KEYS = (
    "annotations_deleted",
    "annotations_rewritten",
    "dataset_outputs_written",
    "images_deleted",
    "images_moved",
)


def record_stage_b_taxonomy_decision(
    *,
    splits_dir: str | Path,
    rdd_decision_manifest_path: str | Path,
    pothole_mix_audit_report_path: str | Path,
    pothole_mix_review_manifest_path: str | Path,
    pothole_mix_review_archive_path: str | Path,
    pothole_mix_review_archive_sha256: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Record the three-class scope against exact upstream evidence."""

    splits = Path(splits_dir).resolve()
    rdd_path = Path(rdd_decision_manifest_path).resolve()
    audit_path = Path(pothole_mix_audit_report_path).resolve()
    review_path = Path(pothole_mix_review_manifest_path).resolve()
    archive_path = Path(pothole_mix_review_archive_path).resolve()
    destination = Path(output_dir).resolve()
    archive_sha256 = _validate_request(
        splits=splits,
        destination=destination,
        archive_sha256=pothole_mix_review_archive_sha256,
    )

    rdd = _load_json(
        rdd_path,
        expected_mode="read_only_rdd_source_class_decision",
        label="RDD decision manifest",
    )
    audit = _load_json(
        audit_path,
        expected_mode="read_only_pothole_mix_selected_zip_audit",
        label="Pothole-Mix audit report",
    )
    review = _load_json(
        review_path,
        expected_mode="pothole_mix_selected_zip_review_gallery",
        label="Pothole-Mix review manifest",
    )
    _validate_dataset_read_only(rdd, label="RDD decision manifest")
    inputs = _normalize_inputs(rdd.get("inputs"))
    _validate_current_splits(splits, inputs)
    decisions = _validate_decisions(rdd.get("decisions"))
    selected_pairs = _validate_pothole_mix_audit(audit)
    _validate_pothole_mix_review(
        review,
        review_path=review_path,
        audit_path=audit_path,
        audit=audit,
    )
    _validate_review_archive(
        archive_path,
        expected_sha256=archive_sha256,
        audit_path=audit_path,
        review_path=review_path,
        review=review,
    )

    revised, changed_to_rejected = _apply_taxonomy(decisions)
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "inputs": list(inputs),
        "upstream_evidence": {
            "rdd_decision_manifest": _evidence_file(rdd_path),
            "pothole_mix_audit_report": _evidence_file(audit_path),
            "pothole_mix_review_manifest": _evidence_file(review_path),
            "pothole_mix_review_archive": {
                "path": str(archive_path),
                "sha256": archive_sha256,
            },
        },
        "decision_basis": {
            "kind": "user_directed_methodology_scope_decision",
            "pothole": (
                "Removed because no current source has accepted class-specific "
                "Pothole instance masks."
            ),
            "manhole": (
                "Removed because the current Kaggle-only source is bbox-derived."
            ),
            "patch": (
                "Removed because the current RDD-only source has no accepted "
                "class-wide instance-mask policy."
            ),
        },
        "final_taxonomy": {
            "class_order": list(FINAL_CLASS_ORDER),
            "class_ids": {
                class_name: class_id
                for class_id, class_name in enumerate(FINAL_CLASS_ORDER)
            },
            "removed_classes": list(REMOVED_CLASSES),
            "scope_frozen": True,
        },
        "pothole_mix_scope": {
            "selected_pairs_by_class": selected_pairs,
            "excluded_selected_pothole_pairs": selected_pairs["Pothole"],
            "remaining_selected_crack_pairs": sum(
                selected_pairs[class_name] for class_name in FINAL_CLASS_ORDER
            ),
            "source_files_deleted": 0,
        },
        "summary": _build_summary(
            revised,
            changed_to_rejected=changed_to_rejected,
        ),
        "breakdowns": _build_breakdowns(revised),
        "decisions": revised,
        "remaining_r4_requirements": [
            "class-specific mask correctness for all three crack classes",
            "frozen and defensible crack instance definition",
            "source-aware split identity and independent class-support counts",
        ],
        "read_only": {key: 0 for key in _DATASET_READ_ONLY_KEYS},
    }
    publish_stage_b_taxonomy_decision(destination, report)
    return report


def _validate_request(
    *,
    splits: Path,
    destination: Path,
    archive_sha256: str,
) -> str:
    if not splits.is_dir():
        raise FileNotFoundError(f"Split dataset directory does not exist: {splits}")
    if destination == splits or destination.is_relative_to(splits):
        raise ValueError(
            "Taxonomy decision output directory must not be inside data/splits"
        )
    if destination.exists():
        raise FileExistsError(
            f"Taxonomy decision output directory already exists: {destination}"
        )
    normalized = str(archive_sha256).strip()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            "pothole_mix_review_archive_sha256 must contain 64 lowercase "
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


def _validate_dataset_read_only(report: dict[str, Any], *, label: str) -> None:
    read_only = report.get("read_only")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0 for key in _DATASET_READ_ONLY_KEYS
    ):
        raise ValueError(f"{label} does not carry the expected read-only guarantee")


def _normalize_inputs(raw: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("RDD decision inputs must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("RDD decision input records must be objects")
        split = item.get("split")
        path = item.get("path")
        sha256 = item.get("sha256")
        if (
            not isinstance(split, str)
            or not split
            or split in seen
            or not isinstance(path, str)
            or not path
            or not isinstance(sha256, str)
            or _SHA256_PATTERN.fullmatch(sha256) is None
        ):
            raise ValueError("RDD decision contains an invalid split input")
        seen.add(split)
        normalized.append(dict(item))
    return tuple(normalized)


def _validate_current_splits(
    splits: Path,
    inputs: Iterable[dict[str, Any]],
) -> None:
    for item in inputs:
        annotation_path = (splits / item["path"]).resolve()
        if not annotation_path.is_relative_to(splits):
            raise ValueError(f"Split evidence path escapes data/splits: {item['path']}")
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Current split annotation is missing: {annotation_path}"
            )
        if _sha256_file(annotation_path) != item["sha256"]:
            raise ValueError(
                f"{item['split']} current split SHA-256 differs from the "
                "RDD decision evidence"
            )


def _validate_decisions(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("RDD decision records must be a non-empty list")
    decisions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    classes: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("RDD decision records must contain objects")
        split = item.get("split")
        annotation_id = item.get("annotation_id")
        key = (str(split), str(annotation_id))
        category = item.get("category_name")
        if (
            key in seen
            or not isinstance(split, str)
            or not split
            or "annotation_id" not in item
            or not isinstance(item.get("source_dataset"), str)
            or not isinstance(category, str)
            or item.get("disposition") not in _DISPOSITIONS
            or not isinstance(item.get("reasons"), list)
            or any(not isinstance(reason, str) for reason in item["reasons"])
        ):
            raise ValueError(f"Invalid RDD decision record: {key!r}")
        seen.add(key)
        classes.add(category)
        decisions.append(_copy_decision(item))
    if classes != EXPECTED_CURRENT_CLASSES:
        raise ValueError(
            "RDD decision classes do not match the expected six-class Stage-B "
            "taxonomy"
        )
    return decisions


def _validate_pothole_mix_audit(audit: dict[str, Any]) -> dict[str, int]:
    totals = audit.get("totals")
    pairing = audit.get("pairing")
    classes = audit.get("classes")
    if (
        not isinstance(totals, dict)
        or totals.get("mask_integrity_gate_passed") is not True
        or totals.get("training_dataset_ready") is not False
        or not isinstance(pairing, dict)
        or pairing.get("pairing_gate_passed") is not True
        or not isinstance(classes, list)
    ):
        raise ValueError("Pothole-Mix audit did not pass its raw integrity gates")
    counts: dict[str, int] = {}
    for item in classes:
        if not isinstance(item, dict):
            raise ValueError("Pothole-Mix audit classes must contain objects")
        class_name = item.get("canonical_class")
        pairs = item.get("pairs")
        if (
            not isinstance(class_name, str)
            or class_name in counts
            or not isinstance(pairs, int)
            or pairs <= 0
        ):
            raise ValueError("Pothole-Mix audit contains an invalid class summary")
        counts[class_name] = pairs
    if set(counts) != {
        "Pothole",
        "Alligator Crack",
        "Longitudinal Crack",
        "Transverse Crack",
    }:
        raise ValueError("Pothole-Mix audit does not cover the expected four classes")
    if sum(counts.values()) != totals.get("pairs"):
        raise ValueError("Pothole-Mix class counts differ from the audited total")
    return counts


def _validate_pothole_mix_review(
    review: dict[str, Any],
    *,
    review_path: Path,
    audit_path: Path,
    audit: dict[str, Any],
) -> None:
    audit_evidence = review.get("audit")
    if not isinstance(audit_evidence, dict):
        raise ValueError("Pothole-Mix review must reference its audit report")
    if audit_evidence.get("sha256") != _sha256_file(audit_path):
        raise ValueError("Pothole-Mix review audit report SHA-256 differs")
    samples = review.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Pothole-Mix review samples must be a non-empty list")
    if len(samples) != review.get("summary", {}).get("previews"):
        raise ValueError("Pothole-Mix review preview count is inconsistent")
    expected_classes = {
        item["canonical_class"] for item in audit["classes"]
    }
    observed_classes: set[str] = set()
    review_root = review_path.parent.resolve()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Pothole-Mix review samples must contain objects")
        class_name = sample.get("canonical_class")
        preview = sample.get("preview")
        preview_sha256 = sample.get("preview_sha256")
        if (
            not isinstance(class_name, str)
            or not isinstance(preview, str)
            or not preview
            or not isinstance(preview_sha256, str)
            or _SHA256_PATTERN.fullmatch(preview_sha256) is None
        ):
            raise ValueError("Pothole-Mix review sample evidence is invalid")
        preview_path = (review_root / preview).resolve()
        if not preview_path.is_relative_to(review_root):
            raise ValueError(f"Pothole-Mix preview escapes its directory: {preview}")
        if not preview_path.is_file():
            raise FileNotFoundError(
                f"Pothole-Mix review preview is missing: {preview_path}"
            )
        if _sha256_file(preview_path) != preview_sha256:
            raise ValueError(f"Pothole-Mix review preview SHA-256 differs: {preview}")
        observed_classes.add(class_name)
    if observed_classes != expected_classes:
        raise ValueError(
            "Pothole-Mix review does not contain evidence for every audited class"
        )


def _validate_review_archive(
    archive_path: Path,
    *,
    expected_sha256: str,
    audit_path: Path,
    review_path: Path,
    review: dict[str, Any],
) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Pothole-Mix review archive does not exist: {archive_path}"
        )
    if _sha256_file(archive_path) != expected_sha256:
        raise ValueError(
            "Pothole-Mix review archive SHA-256 differs from the expected value"
        )
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            files = _index_safe_archive_files(archive)
            expected_files = (
                ("audit_report.json", audit_path),
                ("manifest.json", review_path),
            )
            for relative, local_path in expected_files:
                member = _unique_archive_member(files, relative)
                handle = archive.extractfile(member)
                if (
                    handle is None
                    or hashlib.sha256(handle.read()).hexdigest()
                    != _sha256_file(local_path)
                ):
                    raise ValueError(
                        f"Pothole-Mix review archive differs for {relative}"
                    )
            for sample in review["samples"]:
                member = _unique_archive_member(files, sample["preview"])
                handle = archive.extractfile(member)
                if (
                    handle is None
                    or hashlib.sha256(handle.read()).hexdigest()
                    != sample["preview_sha256"]
                ):
                    raise ValueError(
                        "Pothole-Mix review archive preview SHA-256 differs: "
                        f"{sample['preview']}"
                    )
    except tarfile.TarError as exc:
        raise ValueError(
            f"Pothole-Mix review archive is invalid: {archive_path}"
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
                f"Pothole-Mix review archive contains an unsafe path: {member.name}"
            )
        if member.isfile():
            if normalized in files:
                raise ValueError(
                    "Pothole-Mix review archive contains a duplicate path: "
                    f"{member.name}"
                )
            files[normalized] = member
    return files


def _unique_archive_member(
    files: dict[str, tarfile.TarInfo],
    relative_path: str,
) -> tarfile.TarInfo:
    normalized = relative_path.replace("\\", "/").lstrip("/")
    matches = [
        member
        for name, member in files.items()
        if name == normalized or name.endswith(f"/{normalized}")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Pothole-Mix review archive must contain exactly one "
            f"{relative_path!r}; observed {len(matches)}"
        )
    return matches[0]


def _apply_taxonomy(
    decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    revised: list[dict[str, Any]] = []
    changed_to_rejected = 0
    for original in decisions:
        class_name = original["category_name"]
        if class_name not in REMOVED_CLASSES:
            revised.append(_copy_decision(original))
            continue
        if original["disposition"] != "rejected":
            changed_to_rejected += 1
        reasons = list(original["reasons"])
        if REMOVAL_REASON not in reasons:
            reasons.append(REMOVAL_REASON)
        revised.append(
            {
                **_copy_decision(original),
                "disposition": "rejected",
                "reasons": reasons,
                "taxonomy_resolution": {
                    "disposition": "rejected",
                    "reason": REMOVAL_REASON,
                },
            }
        )
    return revised, changed_to_rejected


def _copy_decision(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    for key in ("reasons", "geometry_flags", "image_flags", "evidence_flags"):
        if isinstance(copied.get(key), list):
            copied[key] = list(copied[key])
    return copied


def _build_summary(
    decisions: list[dict[str, Any]],
    *,
    changed_to_rejected: int,
) -> dict[str, Any]:
    counts = Counter(item["disposition"] for item in decisions)
    return {
        "annotations_total": len(decisions),
        "changed_to_rejected": changed_to_rejected,
        "quarantined": counts["quarantined"],
        "r4_exit_gate_passed": False,
        "rejected": counts["rejected"],
        "retained": counts["retained"],
        "taxonomy_scope_frozen": True,
        "training_dataset_ready": False,
    }


def _build_breakdowns(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    by_class: dict[str, Counter[str]] = defaultdict(Counter)
    by_reason: Counter[str] = Counter()
    for item in decisions:
        disposition = item["disposition"]
        by_source[item["source_dataset"]][disposition] += 1
        by_class[item["category_name"]][disposition] += 1
        by_reason.update(item["reasons"])
    return {
        "by_source": _complete_breakdown(by_source),
        "by_class": _complete_breakdown(by_class),
        "by_reason": dict(sorted(by_reason.items())),
    }


def _complete_breakdown(
    raw: dict[str, Counter[str]],
) -> dict[str, dict[str, int]]:
    return {
        name: {
            disposition: counts[disposition]
            for disposition in ("retained", "quarantined", "rejected")
        }
        for name, counts in sorted(raw.items())
    }


def _evidence_file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha256_file(path)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
