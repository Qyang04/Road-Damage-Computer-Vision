"""Recover selected crack provenance by exact hashes without extracting ZIPs."""

from __future__ import annotations

import hashlib
import json
import re
import stat
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from src.data.pothole_mix_provenance_artifacts import (
    publish_pothole_mix_provenance,
)

SCHEMA_VERSION = "1.0"
MODE = "read_only_pothole_mix_candidate_provenance_reconstruction"
FINAL_CLASS_ORDER = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)
POTHOLE_CLASS = "Pothole"
ORIGINAL_SPLITS = frozenset(("testing", "training", "validation"))
ORIGINAL_SUBDATASETS = frozenset(
    (
        "cnr-road-dataset",
        "crack500",
        "cracks-and-potholes-in-road",
        "edmcrack600",
        "gaps384",
        "pothole600",
    )
)
IMAGE_SUFFIXES = frozenset((".bmp", ".jpeg", ".jpg", ".png"))
MASK_SUFFIXES = frozenset((".bmp", ".jpeg", ".jpg", ".png"))
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_AUDIT_READ_ONLY_KEYS = (
    "archive_members_extracted",
    "archive_members_rewritten",
    "dataset_outputs_written",
    "images_modified",
    "masks_modified",
)
_POLICY_READ_ONLY_KEYS = (
    "archive_members_extracted",
    "dataset_outputs_written",
    "images_modified",
    "masks_modified",
    "split_files_modified",
)


@dataclass(frozen=True)
class _OriginalEntry:
    kind: str
    member: str
    split: str
    stem: str
    subdataset: str


@dataclass(frozen=True)
class _EvidenceFile:
    path: Path
    sha256: str
    snapshot: tuple[int, int]


def reconstruct_pothole_mix_candidate_provenance(
    *,
    selected_archive_path: str | Path,
    selected_archive_sha256: str,
    original_archive_path: str | Path,
    original_archive_sha256: str,
    selected_audit_report_path: str | Path,
    comparison_report_path: str | Path,
    conversion_policy_manifest_path: str | Path,
    conversion_policy_manifest_sha256: str,
    output_dir: str | Path,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Match accepted crack pairs to one original split/subdataset by hashes."""

    selected_path = Path(selected_archive_path).resolve()
    original_path = Path(original_archive_path).resolve()
    audit_path = Path(selected_audit_report_path).resolve()
    comparison_path = Path(comparison_report_path).resolve()
    policy_path = Path(conversion_policy_manifest_path).resolve()
    destination = Path(output_dir).resolve()
    selected_hash, original_hash, policy_hash = _validate_request(
        selected_path=selected_path,
        selected_sha256=selected_archive_sha256,
        original_path=original_path,
        original_sha256=original_archive_sha256,
        policy_sha256=conversion_policy_manifest_sha256,
        destination=destination,
    )
    selected_snapshot = _file_snapshot(selected_path)
    original_snapshot = _file_snapshot(original_path)
    observed_selected = _sha256_file(selected_path)
    if observed_selected != selected_hash:
        raise ValueError(
            f"Selected archive SHA-256 differs: expected {selected_hash}, "
            f"observed {observed_selected}"
        )
    observed_original = _sha256_file(original_path)
    if observed_original != original_hash:
        raise ValueError(
            f"Original archive SHA-256 differs: expected {original_hash}, "
            f"observed {observed_original}"
        )

    audit, audit_evidence = _load_json_evidence(
        audit_path,
        expected_mode="read_only_pothole_mix_selected_zip_audit",
        label="selected archive audit report",
    )
    comparison, comparison_evidence = _load_json_evidence(
        comparison_path,
        expected_mode="read_only_pothole_mix_crack_conversion_comparison",
        label="conversion comparison report",
    )
    policy, policy_evidence = _load_json_evidence(
        policy_path,
        expected_mode="read_only_pothole_mix_conversion_policy_decision",
        label="conversion policy manifest",
    )
    if policy_evidence.sha256 != policy_hash:
        raise ValueError("Conversion policy manifest SHA-256 differs")
    audited_pairs = _validate_evidence_chain(
        audit=audit,
        audit_sha256=audit_evidence.sha256,
        comparison=comparison,
        comparison_sha256=comparison_evidence.sha256,
        policy=policy,
        selected_archive_sha256=selected_hash,
        selected_archive_bytes=selected_path.stat().st_size,
    )
    candidate_pairs, policy_counts = _candidate_pairs(
        policy,
        audited_pairs=audited_pairs,
    )
    try:
        with zipfile.ZipFile(original_path) as archive:
            original_index, hash_index = _index_original_archive(
                archive,
                progress_callback=progress_callback,
            )
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"Original archive is not a valid ZIP file: {original_path}"
        ) from exc
    if _file_snapshot(selected_path) != selected_snapshot:
        raise ValueError("Selected archive changed during provenance reconstruction")
    if _file_snapshot(original_path) != original_snapshot:
        raise ValueError("Original archive changed during provenance reconstruction")
    for evidence, label in (
        (audit_evidence, "selected archive audit report"),
        (comparison_evidence, "conversion comparison report"),
        (policy_evidence, "conversion policy manifest"),
    ):
        _assert_evidence_unchanged(evidence, label=label)

    candidates = [
        _resolve_candidate(pair, hash_index=hash_index)
        for pair in candidate_pairs
    ]
    report = _build_report(
        selected_path=selected_path,
        selected_hash=selected_hash,
        original_path=original_path,
        original_hash=original_hash,
        audit_evidence=audit_evidence,
        comparison_evidence=comparison_evidence,
        policy_evidence=policy_evidence,
        audited_pairs=audited_pairs,
        policy_counts=policy_counts,
        original_index=original_index,
        candidates=candidates,
    )
    publish_pothole_mix_provenance(destination, report)
    return report


def _validate_request(
    *,
    selected_path: Path,
    selected_sha256: str,
    original_path: Path,
    original_sha256: str,
    policy_sha256: str,
    destination: Path,
) -> tuple[str, str, str]:
    if not selected_path.is_file():
        raise FileNotFoundError(f"Selected archive does not exist: {selected_path}")
    if not original_path.is_file():
        raise FileNotFoundError(f"Original archive does not exist: {original_path}")
    if selected_path == original_path:
        raise ValueError("Selected and original archives must be different files")
    if destination.exists():
        raise FileExistsError(
            f"Provenance output directory already exists: {destination}"
        )
    return (
        _normalized_sha256(selected_sha256, label="selected_archive_sha256"),
        _normalized_sha256(original_sha256, label="original_archive_sha256"),
        _normalized_sha256(
            policy_sha256,
            label="conversion_policy_manifest_sha256",
        ),
    )


def _normalized_sha256(value: str, *, label: str) -> str:
    normalized = str(value).strip()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            f"{label} must contain 64 lowercase hexadecimal characters"
        )
    return normalized


def _load_json_evidence(
    path: Path,
    *,
    expected_mode: str,
    label: str,
) -> tuple[dict[str, Any], _EvidenceFile]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    snapshot_before = _file_snapshot(path)
    try:
        payload = path.read_bytes()
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    snapshot_after = _file_snapshot(path)
    if snapshot_after != snapshot_before:
        raise ValueError(f"{label} changed while it was being read")
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{label} schema_version must be {SCHEMA_VERSION!r}")
    if value.get("mode") != expected_mode:
        raise ValueError(f"{label} mode must be {expected_mode!r}")
    return value, _EvidenceFile(
        path=path,
        sha256=hashlib.sha256(payload).hexdigest(),
        snapshot=snapshot_after,
    )


def _validate_evidence_chain(
    *,
    audit: dict[str, Any],
    audit_sha256: str,
    comparison: dict[str, Any],
    comparison_sha256: str,
    policy: dict[str, Any],
    selected_archive_sha256: str,
    selected_archive_bytes: int,
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    archive = audit.get("archive")
    pairing = audit.get("pairing")
    totals = audit.get("totals")
    if (
        not isinstance(archive, dict)
        or archive.get("sha256") != selected_archive_sha256
        or archive.get("bytes") != selected_archive_bytes
        or not isinstance(pairing, dict)
        or pairing.get("pairing_gate_passed") is not True
        or not isinstance(totals, dict)
        or totals.get("mask_integrity_gate_passed") is not True
        or totals.get("training_dataset_ready") is not False
    ):
        raise ValueError("selected archive audit identity or gate status is invalid")
    _validate_read_only(
        audit,
        keys=_AUDIT_READ_ONLY_KEYS,
        label="selected archive audit",
    )
    audited_pairs = _validated_audit_pairs(audit)
    if (
        pairing.get("pairs") != len(audited_pairs)
        or totals.get("pairs") != len(audited_pairs)
    ):
        raise ValueError("selected archive audit pair counts are inconsistent")

    comparison_source = comparison.get("source_archive")
    comparison_upstream = comparison.get("upstream_evidence", {}).get(
        "pothole_mix_audit_report"
    )
    comparison_summary = comparison.get("summary")
    crack_pairs = sum(
        pair["canonical_class"] in FINAL_CLASS_ORDER
        for pair in audited_pairs.values()
    )
    pothole_pairs = sum(
        pair["canonical_class"] == POTHOLE_CLASS
        for pair in audited_pairs.values()
    )
    if (
        not isinstance(comparison_source, dict)
        or comparison_source.get("sha256") != selected_archive_sha256
        or not isinstance(comparison_upstream, dict)
        or comparison_upstream.get("sha256") != audit_sha256
        or not isinstance(comparison_summary, dict)
        or comparison_summary.get("comparison_completed") is not True
        or comparison_summary.get("pairs") != crack_pairs
        or comparison_summary.get("excluded_pothole_pairs") != pothole_pairs
        or comparison_summary.get("training_dataset_ready") is not False
    ):
        raise ValueError("conversion comparison evidence chain is inconsistent")

    policy_upstream = policy.get("upstream_evidence", {}).get("comparison_report")
    if (
        not isinstance(policy_upstream, dict)
        or policy_upstream.get("sha256") != comparison_sha256
    ):
        raise ValueError("conversion policy comparison report SHA-256 differs")
    expected_ids = {
        class_name: index for index, class_name in enumerate(FINAL_CLASS_ORDER)
    }
    taxonomy = policy.get("taxonomy")
    summary = policy.get("summary")
    conversion_policy = policy.get("conversion_policy")
    capacity_policy = policy.get("capacity_policy")
    if (
        not isinstance(taxonomy, dict)
        or tuple(taxonomy.get("class_order", ())) != FINAL_CLASS_ORDER
        or taxonomy.get("class_ids") != expected_ids
        or not isinstance(summary, dict)
        or summary.get("conversion_policy_frozen") is not True
        or summary.get("proxy_instance_definition_frozen") is not True
        or summary.get("comparison_pairs") != crack_pairs
        or summary.get("training_dataset_ready") is not False
        or not isinstance(conversion_policy, dict)
        or conversion_policy.get("accepted") is not True
        or conversion_policy.get("current_merge_gap_px") != 7
        or conversion_policy.get("instance_identity")
        != "proxy_not_human_annotated"
        or not isinstance(capacity_policy, dict)
        or capacity_policy.get("query_capacity") != 100
    ):
        raise ValueError("conversion policy scope or gate status is invalid")
    _validate_read_only(
        policy,
        keys=_POLICY_READ_ONLY_KEYS,
        label="conversion policy",
    )
    return audited_pairs


def _validate_read_only(
    report: dict[str, Any],
    *,
    keys: tuple[str, ...],
    label: str,
) -> None:
    read_only = report.get("read_only")
    if not isinstance(read_only, dict) or any(
        read_only.get(key) != 0 for key in keys
    ):
        raise ValueError(f"{label} lacks its read-only guarantee")


def _validated_audit_pairs(
    audit: dict[str, Any],
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    raw_pairs = audit.get("pairs")
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ValueError("selected archive audit pairs must be a non-empty list")
    indexed: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    allowed_classes = frozenset((*FINAL_CLASS_ORDER, POTHOLE_CLASS))
    for raw in raw_pairs:
        if not isinstance(raw, dict):
            raise ValueError("selected archive audit pair records must be objects")
        class_name = raw.get("canonical_class")
        stem = raw.get("canonical_stem")
        image_member = raw.get("image_member")
        mask_member = raw.get("mask_member")
        image = raw.get("image")
        mask = raw.get("mask")
        if (
            class_name not in allowed_classes
            or not isinstance(stem, str)
            or not stem
            or not isinstance(image_member, str)
            or not image_member
            or not isinstance(mask_member, str)
            or not mask_member
            or not isinstance(image, dict)
            or not isinstance(mask, dict)
            or _SHA256_PATTERN.fullmatch(str(image.get("sha256", ""))) is None
            or _SHA256_PATTERN.fullmatch(str(mask.get("sha256", ""))) is None
        ):
            raise ValueError("selected archive audit contains an invalid pair")
        key = (class_name, stem, image_member, mask_member)
        if key in indexed:
            raise ValueError("selected archive audit contains a duplicate pair")
        indexed[key] = dict(raw)
    return indexed


def _candidate_pairs(
    policy: dict[str, Any],
    *,
    audited_pairs: dict[tuple[str, str, str, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    raw_decisions = policy.get("pair_decisions")
    if not isinstance(raw_decisions, list) or not raw_decisions:
        raise ValueError("conversion policy decisions must be a non-empty list")
    decisions: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    counts: Counter[str] = Counter()
    for raw in raw_decisions:
        if not isinstance(raw, dict):
            raise ValueError("conversion policy decisions must be objects")
        key = (
            raw.get("canonical_class"),
            raw.get("canonical_stem"),
            raw.get("image_member"),
            raw.get("mask_member"),
        )
        disposition = raw.get("disposition")
        if (
            key in seen
            or key not in audited_pairs
            or key[0] not in FINAL_CLASS_ORDER
            or disposition not in ("candidate", "quarantined")
        ):
            raise ValueError("conversion policy contains an invalid pair decision")
        seen.add(key)
        counts[disposition] += 1
        if disposition == "candidate":
            decisions.append(audited_pairs[key])
    summary = policy["summary"]
    if (
        len(raw_decisions) != summary.get("comparison_pairs")
        or counts["candidate"] != summary.get("candidate_pairs")
        or counts["quarantined"] != summary.get("quarantined_over_capacity")
    ):
        raise ValueError("conversion policy decision counts are inconsistent")
    decisions.sort(
        key=lambda pair: (
            FINAL_CLASS_ORDER.index(pair["canonical_class"]),
            pair["canonical_stem"].casefold(),
            pair["image_member"],
        )
    )
    return decisions, {
        "candidate": counts["candidate"],
        "quarantined": counts["quarantined"],
    }


def _index_original_archive(
    archive: zipfile.ZipFile,
    *,
    progress_callback: Callable[[str], None] | None,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
]:
    members = archive.infolist()
    names: set[str] = set()
    folded_names: set[str] = set()
    entries: dict[tuple[str, str, str, str], _OriginalEntry] = {}
    auxiliary_files = 0
    file_count = 0
    for member in members:
        normalized = member.filename.replace("\\", "/")
        path = PurePosixPath(normalized)
        folded = normalized.casefold()
        mode = member.external_attr >> 16
        if (
            path.is_absolute()
            or ".." in path.parts
            or any(part.endswith(":") for part in path.parts)
        ):
            raise ValueError(
                f"Original archive contains an unsafe path: {member.filename}"
            )
        if member.flag_bits & 0x1:
            raise ValueError(
                f"Original archive contains an encrypted file: {member.filename}"
            )
        if stat.S_ISLNK(mode):
            raise ValueError(
                f"Original archive contains a symbolic link: {member.filename}"
            )
        if normalized in names or folded in folded_names:
            raise ValueError(
                f"Original archive contains a duplicate path: {member.filename}"
            )
        names.add(normalized)
        folded_names.add(folded)
        if member.is_dir():
            continue
        file_count += 1
        entry = _parse_original_member(path)
        if entry is None:
            auxiliary_files += 1
            continue
        key = (
            entry.split,
            entry.subdataset,
            entry.kind,
            entry.stem.casefold(),
        )
        if key in entries:
            raise ValueError(
                "Original archive contains duplicate split/subdataset/kind/stem: "
                f"{entry.split}/{entry.subdataset}/{entry.kind}/{entry.stem}"
            )
        entries[key] = entry

    paired_keys = sorted(
        {
            (split, source, stem)
            for split, source, kind, stem in entries
            if kind == "image"
            and (split, source, "mask", stem) in entries
        }
    )
    image_entries = sum(key[2] == "image" for key in entries)
    mask_entries = sum(key[2] == "mask" for key in entries)
    orphan_images = image_entries - len(paired_keys)
    orphan_masks = mask_entries - len(paired_keys)
    exact_pairs: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(
        list
    )
    image_hashes: set[str] = set()
    mask_hashes: set[str] = set()
    for index, (split, source, stem_key) in enumerate(paired_keys, start=1):
        image_entry = entries[(split, source, "image", stem_key)]
        mask_entry = entries[(split, source, "mask", stem_key)]
        image_sha = _sha256_zip_member(archive, image_entry.member)
        mask_sha = _sha256_zip_member(archive, mask_entry.member)
        image_hashes.add(image_sha)
        mask_hashes.add(mask_sha)
        exact_pairs[(image_sha, mask_sha)].append(
            {
                "image_member": image_entry.member,
                "image_stem": image_entry.stem,
                "mask_member": mask_entry.member,
                "mask_stem": mask_entry.stem,
                "split": split,
                "subdataset": source,
            }
        )
        if progress_callback is not None and (
            index == 1 or index % 250 == 0 or index == len(paired_keys)
        ):
            progress_callback(
                f"indexed {index}/{len(paired_keys)} original image-mask pairs"
            )
    for matches in exact_pairs.values():
        matches.sort(
            key=lambda item: (
                item["split"],
                item["subdataset"],
                item["image_member"],
                item["mask_member"],
            )
        )
    splits = sorted({key[0] for key in paired_keys})
    subdatasets = sorted({key[1] for key in paired_keys})
    if set(splits) != ORIGINAL_SPLITS:
        raise ValueError(
            "Original archive split coverage differs: "
            f"expected={sorted(ORIGINAL_SPLITS)}, observed={splits}"
        )
    if set(subdatasets) != ORIGINAL_SUBDATASETS:
        raise ValueError(
            "Original archive subdataset coverage differs: "
            f"expected={sorted(ORIGINAL_SUBDATASETS)}, observed={subdatasets}"
        )
    return (
        {
            "auxiliary_files": auxiliary_files,
            "complete_pairs": len(paired_keys),
            "files": file_count,
            "image_files": image_entries,
            "mask_files": mask_entries,
            "members": len(members),
            "orphan_images": orphan_images,
            "orphan_masks": orphan_masks,
            "splits": splits,
            "subdatasets": subdatasets,
        },
        {
            "exact_pairs": dict(exact_pairs),
            "image_hashes": image_hashes,
            "mask_hashes": mask_hashes,
        },
    )


def _parse_original_member(path: PurePosixPath) -> _OriginalEntry | None:
    lowered = [part.casefold() for part in path.parts]
    try:
        anchor = lowered.index("pothole-mix")
    except ValueError:
        return None
    relative = path.parts[anchor + 1 :]
    if len(relative) != 4:
        return None
    split, subdataset, folder, filename = relative
    split_lower = split.casefold()
    source_lower = subdataset.casefold()
    folder_lower = folder.casefold()
    suffix = PurePosixPath(filename).suffix.casefold()
    if folder_lower == "images":
        if suffix not in IMAGE_SUFFIXES:
            raise ValueError(
                f"Original archive contains an unsupported image: {path}"
            )
        kind = "image"
    elif folder_lower == "masks":
        if suffix not in MASK_SUFFIXES:
            raise ValueError(
                f"Original archive contains an unsupported mask: {path}"
            )
        kind = "mask"
    else:
        return None
    if split_lower not in ORIGINAL_SPLITS:
        raise ValueError(f"Original archive contains an unknown split: {split}")
    if source_lower not in ORIGINAL_SUBDATASETS:
        raise ValueError(
            f"Original archive contains an unknown subdataset: {subdataset}"
        )
    return _OriginalEntry(
        kind=kind,
        member=path.as_posix(),
        split=split_lower,
        stem=PurePosixPath(filename).stem,
        subdataset=source_lower,
    )


def _resolve_candidate(
    pair: dict[str, Any],
    *,
    hash_index: dict[str, Any],
) -> dict[str, Any]:
    image_sha = pair["image"]["sha256"]
    mask_sha = pair["mask"]["sha256"]
    matches = hash_index["exact_pairs"].get((image_sha, mask_sha), [])
    base = {
        "canonical_class": pair["canonical_class"],
        "canonical_stem": pair["canonical_stem"],
        "selected": {
            "image_member": pair["image_member"],
            "image_sha256": image_sha,
            "mask_member": pair["mask_member"],
            "mask_sha256": mask_sha,
            "pairing": pair.get("pairing"),
        },
    }
    if len(matches) == 1:
        return {**base, "status": "resolved", "original": dict(matches[0])}
    if len(matches) > 1:
        return {
            **base,
            "status": "ambiguous",
            "reason": "multiple_exact_original_image_mask_pairs",
            "candidates": [dict(item) for item in matches],
        }
    image_known = image_sha in hash_index["image_hashes"]
    mask_known = mask_sha in hash_index["mask_hashes"]
    if image_known and mask_known:
        reason = "exact_image_and_mask_hashes_do_not_form_one_original_pair"
    elif image_known:
        reason = "exact_image_hash_without_matching_mask_hash"
    elif mask_known:
        reason = "exact_mask_hash_without_matching_image_hash"
    else:
        reason = "no_exact_original_image_or_mask_hash_match"
    return {**base, "status": "unresolved", "reason": reason}


def _build_report(
    *,
    selected_path: Path,
    selected_hash: str,
    original_path: Path,
    original_hash: str,
    audit_evidence: _EvidenceFile,
    comparison_evidence: _EvidenceFile,
    policy_evidence: _EvidenceFile,
    audited_pairs: dict[tuple[str, str, str, str], dict[str, Any]],
    policy_counts: dict[str, int],
    original_index: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    statuses = Counter(item["status"] for item in candidates)
    potholes = sum(
        pair["canonical_class"] == POTHOLE_CLASS
        for pair in audited_pairs.values()
    )
    provenance_gate = (
        statuses["resolved"] == len(candidates)
        and statuses["ambiguous"] == 0
        and statuses["unresolved"] == 0
    )
    resolved = [
        item for item in candidates if item["status"] == "resolved"
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "archives": {
            "selected": _archive_evidence(selected_path, selected_hash),
            "original": _archive_evidence(original_path, original_hash),
        },
        "upstream_evidence": {
            "selected_audit_report": _evidence_record(audit_evidence),
            "conversion_comparison_report": _evidence_record(
                comparison_evidence
            ),
            "conversion_policy_manifest": _evidence_record(policy_evidence),
        },
        "algorithm": {
            "filename_only_matches_accepted": False,
            "match_key": (
                "sha256_exact_image_bytes_plus_sha256_exact_mask_bytes"
            ),
            "perceptual_hash_enabled": False,
        },
        "taxonomy": {
            "class_order": list(FINAL_CLASS_ORDER),
            "class_ids": {
                class_name: index
                for index, class_name in enumerate(FINAL_CLASS_ORDER)
            },
        },
        "original_index": original_index,
        "summary": {
            "candidate_ambiguous": statuses["ambiguous"],
            "candidate_pairs": len(candidates),
            "candidate_resolved": statuses["resolved"],
            "candidate_unresolved": statuses["unresolved"],
            "capacity_quarantined_pairs": policy_counts["quarantined"],
            "provenance_gate_passed": provenance_gate,
            "selected_audit_pairs": len(audited_pairs),
            "taxonomy_excluded_pairs": potholes,
            "training_dataset_ready": False,
        },
        "coverage": {
            "resolved_by_class": _resolved_counts(
                resolved,
                key=lambda item: item["canonical_class"],
            ),
            "resolved_by_split": _resolved_counts(
                resolved,
                key=lambda item: item["original"]["split"],
            ),
            "resolved_by_subdataset": _resolved_counts(
                resolved,
                key=lambda item: item["original"]["subdataset"],
            ),
            "unresolved_reasons": dict(
                sorted(
                    Counter(
                        item["reason"]
                        for item in candidates
                        if item["status"] != "resolved"
                    ).items()
                )
            ),
        },
        "candidates": candidates,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
        },
    }


def _resolved_counts(
    records: list[dict[str, Any]],
    *,
    key: Callable[[dict[str, Any]], str],
) -> dict[str, int]:
    return dict(sorted(Counter(key(item) for item in records).items()))


def _archive_evidence(path: Path, sha256: str) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "path": str(path), "sha256": sha256}


def _evidence_record(evidence: _EvidenceFile) -> dict[str, str]:
    return {"path": str(evidence.path), "sha256": evidence.sha256}


def _assert_evidence_unchanged(
    evidence: _EvidenceFile,
    *,
    label: str,
) -> None:
    before_hash = _file_snapshot(evidence.path)
    if before_hash != evidence.snapshot:
        raise ValueError(f"{label} changed during provenance reconstruction")
    observed_hash = _sha256_file(evidence.path)
    after_hash = _file_snapshot(evidence.path)
    if after_hash != evidence.snapshot or observed_hash != evidence.sha256:
        raise ValueError(f"{label} changed during provenance reconstruction")


def _sha256_zip_member(archive: zipfile.ZipFile, member: str) -> str:
    digest = hashlib.sha256()
    with archive.open(member) as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_snapshot(path: Path) -> tuple[int, int]:
    stat_result = path.stat()
    return stat_result.st_size, stat_result.st_mtime_ns
