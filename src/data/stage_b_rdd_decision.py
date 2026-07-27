"""Record the reviewed Stage-B RDD source/class policy without changing data."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Iterable

from src.data.stage_b_rdd_decision_artifacts import publish_rdd_decision

SCHEMA_VERSION = "1.0"
RDD_SOURCE = "rdd_dataset_11_v2"

_POLICY_TEMPLATE: dict[str, dict[str, str]] = {
    "Alligator Crack": {
        "disposition": "rejected",
        "reason": "rdd_alligator_coarse_regions_failed_pixel_boundary_review",
        "review_finding": (
            "All reviewed masks were coarse road regions rather than "
            "crack-boundary instance masks."
        ),
    },
    "Patch": {
        "disposition": "quarantined",
        "reason": (
            "rdd_patch_mixed_quality_requires_exhaustive_review_or_reannotation"
        ),
        "review_finding": (
            "Reviewed masks were mixed; plausible examples were still coarse and "
            "do not justify source-wide retention."
        ),
    },
    "Pothole": {
        "disposition": "rejected",
        "reason": "rdd_pothole_masks_failed_instance_boundary_review",
        "review_finding": (
            "All reviewed masks were ambiguous surface marks or coarse "
            "quadrilaterals rather than defensible pothole masks."
        ),
    },
}
_DISPOSITIONS = frozenset(("retained", "quarantined", "rejected"))
_READ_ONLY_KEYS = (
    "annotations_deleted",
    "annotations_rewritten",
    "dataset_outputs_written",
    "images_deleted",
    "images_moved",
)


def record_stage_b_rdd_decision(
    *,
    splits_dir: str | Path,
    quarantine_manifest_path: str | Path,
    review_manifest_path: str | Path,
    review_archive_path: str | Path,
    review_archive_sha256: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Derive an evidence-bound RDD decision manifest without rewriting COCO."""

    root = Path(splits_dir).resolve()
    quarantine_path = Path(quarantine_manifest_path).resolve()
    review_path = Path(review_manifest_path).resolve()
    archive_path = Path(review_archive_path).resolve()
    destination = Path(output_dir).resolve()
    archive_sha256 = _validate_paths_and_archive_hash(
        root=root,
        destination=destination,
        archive_sha256=review_archive_sha256,
    )

    quarantine = _load_report(
        quarantine_path,
        expected_mode="read_only_quarantine_dry_run",
        label="R3 quarantine manifest",
    )
    review = _load_report(
        review_path,
        expected_mode="read_only_rdd_candidate_review_gallery",
        label="RDD review manifest",
    )
    _validate_review_archive(
        archive_path,
        expected_sha256=archive_sha256,
        review_path=review_path,
        review=review,
    )
    _validate_read_only_report(quarantine, label="R3 quarantine manifest")
    _validate_review_read_only(review)

    quarantine_inputs = _normalize_inputs(
        quarantine.get("inputs"),
        label="R3 quarantine manifest",
    )
    review_inputs = _normalize_inputs(
        review.get("inputs"),
        label="RDD review manifest",
    )
    if quarantine_inputs != review_inputs:
        raise ValueError("RDD review inputs differ from the R3 manifest")
    _validate_current_splits(root, quarantine_inputs)
    _validate_review_upstream(review, quarantine_path)

    decisions = _validate_decisions(quarantine.get("decisions"))
    sample_counts = _validate_review_samples(
        review,
        review_path=review_path,
        decisions=decisions,
    )
    class_policy = _build_class_policy(sample_counts)
    revised, changed_to_rejected = _revise_decisions(
        decisions,
        class_policy=class_policy,
    )
    summary = _build_summary(
        revised,
        changed_to_rejected=changed_to_rejected,
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "read_only_rdd_source_class_decision",
        "inputs": list(quarantine_inputs),
        "upstream_evidence": {
            "r3_quarantine": _evidence_file(quarantine_path),
            "rdd_review_manifest": _evidence_file(review_path),
        },
        "review_evidence": {
            "archive_path": str(archive_path),
            "archive_sha256": archive_sha256,
            "review_scope": (
                "class-stratified sampled RDD nonrectangular candidates across "
                "available splits"
            ),
            "sample_limit": (
                "Source/class decisions are evidence-backed policy decisions; "
                "the gallery does not individually adjudicate every unsampled mask."
            ),
        },
        "class_policy": class_policy,
        "summary": summary,
        "breakdowns": _build_breakdowns(revised),
        "decisions": revised,
        "unresolved_next_gate": {
            "source_dataset": "pothole_mix_manually_classified",
            "status": "quarantined",
            "required_evidence": [
                "original semantic masks",
                "image-mask alignment verification",
                "converted polygon comparison",
                "frozen connected-component instance definition",
            ],
        },
        "read_only": {key: 0 for key in _READ_ONLY_KEYS},
    }
    publish_rdd_decision(destination, report)
    return report


def _validate_paths_and_archive_hash(
    *,
    root: Path,
    destination: Path,
    archive_sha256: str,
) -> str:
    if not root.is_dir():
        raise FileNotFoundError(f"Split dataset directory does not exist: {root}")
    if destination == root or destination.is_relative_to(root):
        raise ValueError(
            f"RDD decision output directory must not be inside the dataset: "
            f"{destination}"
        )
    if destination.exists():
        raise FileExistsError(
            f"RDD decision output directory already exists: {destination}"
        )
    normalized = str(archive_sha256).strip()
    if re.fullmatch(r"[0-9a-f]{64}", normalized) is None:
        raise ValueError(
            "review_archive_sha256 must contain 64 lowercase hexadecimal characters"
        )
    return normalized


def _load_report(
    path: Path,
    *,
    expected_mode: str,
    label: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(report, dict):
        raise ValueError(f"{label} must contain a JSON object")
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{label} schema_version must be {SCHEMA_VERSION!r}")
    if report.get("mode") != expected_mode:
        raise ValueError(f"{label} mode must be {expected_mode!r}")
    return report


def _validate_read_only_report(report: dict[str, Any], *, label: str) -> None:
    read_only = report.get("read_only")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0 for key in _READ_ONLY_KEYS
    ):
        raise ValueError(f"{label} does not carry the expected read-only guarantee")


def _validate_review_read_only(review: dict[str, Any]) -> None:
    read_only = review.get("read_only")
    expected_keys = (*_READ_ONLY_KEYS, "annotations_accepted")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0 for key in expected_keys
    ):
        raise ValueError(
            "RDD review manifest does not carry the expected read-only guarantee"
        )


def _normalize_inputs(raw: Any, *, label: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label} inputs must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in raw:
        if not isinstance(record, dict):
            raise ValueError(f"{label} input records must be objects")
        split = record.get("split")
        path = record.get("path")
        sha256 = record.get("sha256")
        images = record.get("images")
        annotations = record.get("annotations")
        if not isinstance(split, str) or not split or split in seen:
            raise ValueError(f"{label} split inputs must be unique names")
        seen.add(split)
        if (
            not isinstance(path, str)
            or not path
            or not isinstance(sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
            or not isinstance(images, int)
            or images < 0
            or not isinstance(annotations, int)
            or annotations < 0
        ):
            raise ValueError(f"{label} has an invalid input record for {split}")
        normalized.append(
            {
                "split": split,
                "path": path.replace("\\", "/"),
                "sha256": sha256,
                "images": images,
                "annotations": annotations,
            }
        )
    return tuple(normalized)


def _validate_current_splits(
    root: Path,
    inputs: Iterable[dict[str, Any]],
) -> None:
    for record in inputs:
        expected = (root / record["path"]).resolve()
        if not expected.is_relative_to(root):
            raise ValueError(
                f"Split evidence path escapes the dataset: {record['path']}"
            )
        if not expected.is_file():
            raise FileNotFoundError(f"Current split annotation is missing: {expected}")
        if _sha256_file(expected) != record["sha256"]:
            raise ValueError(
                f"{record['split']} current split SHA-256 differs from R3/review "
                "evidence"
            )


def _validate_review_upstream(review: dict[str, Any], quarantine_path: Path) -> None:
    evidence = review.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("RDD review evidence must be an object")
    upstream = evidence.get("r3_quarantine")
    if not isinstance(upstream, dict):
        raise ValueError("RDD review must reference the R3 quarantine manifest")
    expected_sha256 = upstream.get("sha256")
    if expected_sha256 != _sha256_file(quarantine_path):
        raise ValueError(
            "RDD review evidence does not match the R3 manifest SHA-256"
        )


def _validate_review_archive(
    archive_path: Path,
    *,
    expected_sha256: str,
    review_path: Path,
    review: dict[str, Any],
) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(f"RDD review archive does not exist: {archive_path}")
    if _sha256_file(archive_path) != expected_sha256:
        raise ValueError("RDD review archive SHA-256 differs from the expected value")
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            files = _index_safe_archive_files(archive)
            manifest_member = _unique_archive_member(files, "manifest.json")
            manifest_handle = archive.extractfile(manifest_member)
            if manifest_handle is None:
                raise ValueError("RDD review archive manifest is unreadable")
            if hashlib.sha256(manifest_handle.read()).hexdigest() != _sha256_file(
                review_path
            ):
                raise ValueError(
                    "RDD review manifest differs from the reviewed archive"
                )
            samples = review.get("samples")
            if not isinstance(samples, list):
                raise ValueError("RDD review samples must be a list")
            for sample in samples:
                if not isinstance(sample, dict):
                    raise ValueError("RDD review samples must contain objects")
                preview = sample.get("preview")
                preview_sha256 = sample.get("preview_sha256")
                if not isinstance(preview, str) or not isinstance(
                    preview_sha256,
                    str,
                ):
                    raise ValueError("RDD review sample preview evidence is invalid")
                preview_member = _unique_archive_member(files, preview)
                preview_handle = archive.extractfile(preview_member)
                if preview_handle is None:
                    raise ValueError(
                        f"RDD review archive preview is unreadable: {preview}"
                    )
                if (
                    hashlib.sha256(preview_handle.read()).hexdigest()
                    != preview_sha256
                ):
                    raise ValueError(
                        f"RDD review archive preview SHA-256 differs: {preview}"
                    )
    except tarfile.TarError as exc:
        raise ValueError(f"RDD review archive is not a valid tar archive: {archive_path}") from exc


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
            raise ValueError(f"RDD review archive contains an unsafe path: {member.name}")
        if member.isfile():
            if normalized in files:
                raise ValueError(
                    f"RDD review archive contains a duplicate path: {member.name}"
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
            f"RDD review archive must contain exactly one {relative_path!r}; "
            f"observed {len(matches)}"
        )
    return matches[0]


def _validate_decisions(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("R3 decisions must be a non-empty list")
    decisions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for record in raw:
        if not isinstance(record, dict):
            raise ValueError("R3 decisions must contain objects")
        split = record.get("split")
        annotation_id = record.get("annotation_id")
        key = (str(split), str(annotation_id))
        if key in seen:
            raise ValueError(f"duplicate R3 decision key: {key!r}")
        seen.add(key)
        if (
            not isinstance(split, str)
            or not split
            or "annotation_id" not in record
            or not isinstance(record.get("source_dataset"), str)
            or not isinstance(record.get("category_name"), str)
            or record.get("disposition") not in _DISPOSITIONS
            or not isinstance(record.get("reasons"), list)
            or any(not isinstance(reason, str) for reason in record["reasons"])
        ):
            raise ValueError(f"invalid R3 decision record: {key!r}")
        decisions.append(_copy_decision(record))
    return decisions


def _validate_review_samples(
    review: dict[str, Any],
    *,
    review_path: Path,
    decisions: list[dict[str, Any]],
) -> Counter[str]:
    eligible = review.get("eligible_by_class")
    if not isinstance(eligible, dict) or set(eligible) != set(_POLICY_TEMPLATE):
        raise ValueError(
            "RDD review eligible classes must exactly match the reviewed RDD policy"
        )
    if any(not isinstance(count, int) or count <= 0 for count in eligible.values()):
        raise ValueError("RDD review eligible counts must be positive integers")
    if sum(eligible.values()) != review.get("summary", {}).get(
        "candidate_annotations"
    ):
        raise ValueError("RDD review candidate total differs from eligible counts")

    samples = review.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("RDD review samples must be a non-empty list")
    if len(samples) != review.get("summary", {}).get("previews"):
        raise ValueError("RDD review preview total differs from its sample records")

    decision_index = {
        (item["split"], str(item["annotation_id"])): item for item in decisions
    }
    review_root = review_path.parent.resolve()
    sample_counts: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("RDD review samples must contain objects")
        key = (str(sample.get("split")), str(sample.get("annotation_id")))
        if key in seen:
            raise ValueError(f"duplicate RDD review sample: {key!r}")
        seen.add(key)
        decision = decision_index.get(key)
        category = sample.get("category_name")
        if (
            decision is None
            or sample.get("source_dataset") != RDD_SOURCE
            or decision["source_dataset"] != RDD_SOURCE
            or decision["category_name"] != category
            or category not in _POLICY_TEMPLATE
            or sample.get("review_status") != "pending"
        ):
            raise ValueError(f"RDD review sample does not match R3 evidence: {key!r}")
        preview = sample.get("preview")
        preview_sha256 = sample.get("preview_sha256")
        if (
            not isinstance(preview, str)
            or not preview
            or not isinstance(preview_sha256, str)
        ):
            raise ValueError(f"RDD review sample has invalid preview evidence: {key!r}")
        preview_path = (review_root / preview).resolve()
        if not preview_path.is_relative_to(review_root):
            raise ValueError(f"RDD review preview escapes its directory: {preview}")
        if not preview_path.is_file():
            raise FileNotFoundError(f"RDD review preview is missing: {preview_path}")
        if _sha256_file(preview_path) != preview_sha256:
            raise ValueError(f"RDD review preview SHA-256 differs: {preview}")
        sample_counts[str(category)] += 1

    for category in _POLICY_TEMPLATE:
        if sample_counts[category] == 0:
            raise ValueError(f"RDD class {category!r} has no reviewed sample")

    rdd_classes = {
        item["category_name"]
        for item in decisions
        if item["source_dataset"] == RDD_SOURCE
    }
    if rdd_classes != set(_POLICY_TEMPLATE):
        raise ValueError("R3 RDD classes do not exactly match the reviewed policy")
    return sample_counts


def _build_class_policy(
    sample_counts: Counter[str],
) -> dict[str, dict[str, Any]]:
    return {
        category: {
            **policy,
            "reviewed_samples": sample_counts[category],
        }
        for category, policy in _POLICY_TEMPLATE.items()
    }


def _revise_decisions(
    decisions: list[dict[str, Any]],
    *,
    class_policy: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    revised: list[dict[str, Any]] = []
    changed_to_rejected = 0
    for original in decisions:
        if original["source_dataset"] != RDD_SOURCE:
            revised.append(_copy_decision(original))
            continue
        policy = class_policy[original["category_name"]]
        disposition = policy["disposition"]
        if original["disposition"] != "rejected" and disposition == "rejected":
            changed_to_rejected += 1
        reasons = list(original["reasons"])
        if policy["reason"] not in reasons:
            reasons.append(policy["reason"])
        revised.append(
            {
                **_copy_decision(original),
                "disposition": disposition,
                "reasons": reasons,
                "rdd_review_resolution": {
                    "disposition": disposition,
                    "reason": policy["reason"],
                    "reviewed_samples": policy["reviewed_samples"],
                },
            }
        )
    return revised, changed_to_rejected


def _copy_decision(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    for key in ("reasons", "geometry_flags", "image_flags", "evidence_flags"):
        value = copied.get(key)
        if isinstance(value, list):
            copied[key] = list(value)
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
        "rdd_decision_gate_passed": True,
        "rejected": counts["rejected"],
        "retained": counts["retained"],
        "training_dataset_ready": False,
    }


def _build_breakdowns(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    by_class: dict[str, Counter[str]] = defaultdict(Counter)
    by_reason: Counter[str] = Counter()
    for decision in decisions:
        disposition = decision["disposition"]
        by_source[decision["source_dataset"]][disposition] += 1
        by_class[decision["category_name"]][disposition] += 1
        by_reason.update(decision["reasons"])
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
