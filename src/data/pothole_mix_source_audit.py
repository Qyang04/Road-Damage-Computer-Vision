"""Read-only audit of the manually selected Pothole-Mix ZIP archive."""

from __future__ import annotations

import hashlib
import re
import stat
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import cv2  # type: ignore[reportMissingImports]
import numpy as np

from src.data.pothole_mix_source_artifacts import publish_pothole_mix_source_audit

SCHEMA_VERSION = "1.0"
MODE = "read_only_pothole_mix_selected_zip_audit"
CLASS_FOLDER_MAP = {
    "Aligator crack": "Alligator Crack",
    "Longitudinal crack": "Longitudinal Crack",
    "Potholes": "Pothole",
    "Transverse crack": "Transverse Crack",
}
CLASS_ORDER = tuple(CLASS_FOLDER_MAP)
IMAGE_SUFFIXES = frozenset((".jpg", ".jpeg", ".png"))
MASK_SUFFIXES = frozenset((".png",))
POTHOLE_ALIAS_PATTERN = re.compile(r" \(2\) \(1\)$")
VERY_LOW_FOREGROUND_RATIO = 0.0001
VERY_HIGH_FOREGROUND_RATIO = 0.8
RAW_COMPONENT_CAPACITY = 100
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_DIAGNOSTIC_PRIORITY = (
    "dimension_mismatch",
    "empty_by_background_inference",
    "single_colour_mask",
    "over_query_capacity_raw_components",
    "very_high_foreground_ratio",
    "very_low_foreground_ratio",
    "filename_alias",
    "typical",
)


@dataclass(frozen=True)
class _ArchiveEntry:
    source_class_folder: str
    kind: str
    stem: str
    member_name: str


@dataclass(frozen=True)
class _Pair:
    source_class_folder: str
    canonical_class: str
    canonical_stem: str
    image_stem: str
    mask_stem: str
    image_member: str
    mask_member: str
    pairing: str


def audit_pothole_mix_selected_archive(
    *,
    archive_path: str | Path,
    expected_sha256: str,
    output_dir: str | Path,
    samples_per_class: int = 12,
    seed: int = 42,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Audit every selected image/mask pair directly from ZIP bytes."""

    source = Path(archive_path).resolve()
    destination = Path(output_dir).resolve()
    expected_hash = _validate_request(
        source=source,
        destination=destination,
        expected_sha256=expected_sha256,
        samples_per_class=samples_per_class,
    )
    observed_hash = _sha256_file(source)
    if observed_hash != expected_hash:
        raise ValueError(
            f"Archive SHA-256 differs: expected {expected_hash}, "
            f"observed {observed_hash}"
        )

    try:
        with zipfile.ZipFile(source) as archive:
            archive_summary, entries = _validate_and_index_archive(archive)
            pairs, pairing_summary = _pair_entries(entries)
            pair_reports = []
            for index, pair in enumerate(pairs, start=1):
                pair_reports.append(_audit_pair(archive, pair))
                if (
                    progress_callback is not None
                    and (index == 1 or index % 100 == 0 or index == len(pairs))
                ):
                    progress_callback(
                        f"audited {index}/{len(pairs)} image-mask pairs"
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Archive is not a valid ZIP file: {source}") from exc

    if _sha256_file(source) != observed_hash:
        raise ValueError("Archive changed while the read-only audit was running")
    report = _build_report(
        source=source,
        archive_sha256=observed_hash,
        archive_summary=archive_summary,
        pairing_summary=pairing_summary,
        pair_reports=pair_reports,
    )
    selected = _select_review_pairs(
        pair_reports,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    manifest = publish_pothole_mix_source_audit(
        archive_path=source,
        output_dir=destination,
        report=report,
        selected=selected,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    return {"report": report, "manifest": manifest}


def _validate_request(
    *,
    source: Path,
    destination: Path,
    expected_sha256: str,
    samples_per_class: int,
) -> str:
    if not source.is_file():
        raise FileNotFoundError(f"Pothole-Mix selected archive does not exist: {source}")
    normalized_hash = str(expected_sha256).strip()
    if _SHA256_PATTERN.fullmatch(normalized_hash) is None:
        raise ValueError(
            "expected_sha256 must contain 64 lowercase hexadecimal characters"
        )
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive")
    if destination.exists():
        raise FileExistsError(f"Audit output directory already exists: {destination}")
    return normalized_hash


def _validate_and_index_archive(
    archive: zipfile.ZipFile,
) -> tuple[dict[str, int], list[_ArchiveEntry]]:
    members = archive.infolist()
    normalized_names: set[str] = set()
    casefold_names: set[str] = set()
    entries: list[_ArchiveEntry] = []
    uncompressed_bytes = 0
    compressed_bytes = 0

    for member in members:
        normalized = member.filename.replace("\\", "/")
        path = PurePosixPath(normalized)
        lowered = normalized.casefold()
        mode = member.external_attr >> 16
        if (
            path.is_absolute()
            or ".." in path.parts
            or any(part.endswith(":") for part in path.parts)
        ):
            raise ValueError(f"Archive contains an unsafe path: {member.filename}")
        if member.flag_bits & 0x1:
            raise ValueError(f"Archive contains an encrypted file: {member.filename}")
        if stat.S_ISLNK(mode):
            raise ValueError(f"Archive contains a symbolic link: {member.filename}")
        if normalized in normalized_names or lowered in casefold_names:
            raise ValueError(f"Archive contains a duplicate path: {member.filename}")
        normalized_names.add(normalized)
        casefold_names.add(lowered)
        if member.is_dir():
            continue
        uncompressed_bytes += member.file_size
        compressed_bytes += member.compress_size
        entries.append(_parse_file_member(path))

    if not entries:
        raise ValueError("Archive contains no selected Pothole-Mix files")
    return (
        {
            "members": len(members),
            "files": len(entries),
            "uncompressed_bytes": uncompressed_bytes,
            "compressed_bytes": compressed_bytes,
        },
        entries,
    )


def _parse_file_member(path: PurePosixPath) -> _ArchiveEntry:
    lowered_parts = [part.casefold() for part in path.parts]
    try:
        anchor = lowered_parts.index("pothole_mix")
    except ValueError as exc:
        raise ValueError(f"Unexpected archive file outside pothole_mix: {path}") from exc
    relative = path.parts[anchor + 1:]
    if len(relative) != 3:
        raise ValueError(f"Unexpected Pothole-Mix archive layout: {path}")
    source_class, folder, filename = relative
    if source_class not in CLASS_FOLDER_MAP:
        raise ValueError(f"Unexpected Pothole-Mix class folder: {source_class}")
    folder_lower = folder.casefold()
    suffix = PurePosixPath(filename).suffix.lower()
    if folder_lower == "images" and suffix in IMAGE_SUFFIXES:
        kind = "image"
    elif folder_lower == "masks" and suffix in MASK_SUFFIXES:
        kind = "mask"
    else:
        raise ValueError(f"Unexpected Pothole-Mix file type or folder: {path}")
    return _ArchiveEntry(
        source_class_folder=source_class,
        kind=kind,
        stem=PurePosixPath(filename).stem,
        member_name=path.as_posix(),
    )


def _pair_entries(
    entries: list[_ArchiveEntry],
) -> tuple[list[_Pair], dict[str, Any]]:
    indexed: dict[tuple[str, str, str], _ArchiveEntry] = {}
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for entry in entries:
        key = (
            entry.source_class_folder,
            entry.kind,
            entry.stem.casefold(),
        )
        if key in indexed:
            raise ValueError(
                "Archive contains duplicate class/kind/stem entries: "
                f"{entry.source_class_folder}/{entry.kind}/{entry.stem}"
            )
        indexed[key] = entry
        class_counts[entry.source_class_folder][entry.kind] += 1

    observed_classes = set(class_counts)
    if observed_classes != set(CLASS_FOLDER_MAP):
        missing = sorted(set(CLASS_FOLDER_MAP) - observed_classes)
        extra = sorted(observed_classes - set(CLASS_FOLDER_MAP))
        raise ValueError(
            f"Selected archive classes differ; missing={missing}, extra={extra}"
        )

    pairs: list[_Pair] = []
    exact_pairs = 0
    alias_pairs = 0
    for source_class in CLASS_ORDER:
        image_entries = _entries_for(indexed, source_class, "image")
        mask_entries = _entries_for(indexed, source_class, "mask")
        image_stems = set(image_entries)
        mask_stems = set(mask_entries)

        for stem in sorted(image_stems & mask_stems):
            pairs.append(
                _make_pair(
                    image_entries[stem],
                    mask_entries[stem],
                    canonical_stem=mask_entries[stem].stem,
                    pairing="exact",
                )
            )
            exact_pairs += 1

        unmatched_images = image_stems - mask_stems
        unmatched_masks = mask_stems - image_stems
        recovered_masks: set[str] = set()
        if source_class == "Potholes":
            for image_stem in sorted(unmatched_images):
                normalized = POTHOLE_ALIAS_PATTERN.sub("", image_stem)
                if normalized == image_stem or normalized not in unmatched_masks:
                    continue
                if normalized in recovered_masks:
                    raise ValueError(
                        "Pothole filename alias mapping is ambiguous for "
                        f"{image_entries[image_stem].stem}"
                    )
                recovered_masks.add(normalized)
                pairs.append(
                    _make_pair(
                        image_entries[image_stem],
                        mask_entries[normalized],
                        canonical_stem=mask_entries[normalized].stem,
                        pairing="alias",
                    )
                )
                alias_pairs += 1
        recovered_images = {
            pair.image_stem.casefold()
            for pair in pairs
            if pair.source_class_folder == source_class and pair.pairing == "alias"
        }
        remaining_images = unmatched_images - recovered_images
        remaining_masks = unmatched_masks - recovered_masks
        if remaining_images or remaining_masks:
            raise ValueError(
                "Pothole-Mix pairing is incomplete or ambiguous for "
                f"{source_class}: images_without_masks="
                f"{sorted(remaining_images)[:10]}, masks_without_images="
                f"{sorted(remaining_masks)[:10]}"
            )

    pairs.sort(
        key=lambda pair: (
            CLASS_ORDER.index(pair.source_class_folder),
            pair.canonical_stem.casefold(),
            pair.image_member,
        )
    )
    images = sum(counts["image"] for counts in class_counts.values())
    masks = sum(counts["mask"] for counts in class_counts.values())
    return (
        pairs,
        {
            "alias_pairs": alias_pairs,
            "alias_rule": {
                "folder": "Potholes",
                "image_suffix_regex": POTHOLE_ALIAS_PATTERN.pattern,
                "scope": "unpaired image stems only",
            },
            "exact_pairs": exact_pairs,
            "images": images,
            "masks": masks,
            "pairing_gate_passed": len(pairs) == images == masks,
            "pairs": len(pairs),
            "unexpected_files": 0,
        },
    )


def _entries_for(
    indexed: dict[tuple[str, str, str], _ArchiveEntry],
    source_class: str,
    kind: str,
) -> dict[str, _ArchiveEntry]:
    return {
        stem: entry
        for (folder, entry_kind, stem), entry in indexed.items()
        if folder == source_class and entry_kind == kind
    }


def _make_pair(
    image: _ArchiveEntry,
    mask: _ArchiveEntry,
    *,
    canonical_stem: str,
    pairing: str,
) -> _Pair:
    return _Pair(
        source_class_folder=image.source_class_folder,
        canonical_class=CLASS_FOLDER_MAP[image.source_class_folder],
        canonical_stem=canonical_stem,
        image_stem=image.stem,
        mask_stem=mask.stem,
        image_member=image.member_name,
        mask_member=mask.member_name,
        pairing=pairing,
    )


def _audit_pair(
    archive: zipfile.ZipFile,
    pair: _Pair,
) -> dict[str, Any]:
    image_bytes = archive.read(pair.image_member)
    mask_bytes = archive.read(pair.mask_member)
    image = _decode(image_bytes, cv2.IMREAD_COLOR, label=pair.image_member)
    mask_original = _decode(
        mask_bytes,
        cv2.IMREAD_UNCHANGED,
        label=pair.mask_member,
    )
    mask_bgr = _decode(mask_bytes, cv2.IMREAD_COLOR, label=pair.mask_member)
    mask_diagnostics = _mask_diagnostics(mask_bgr)
    image_shape = [int(value) for value in image.shape]
    mask_shape = [int(value) for value in mask_original.shape]
    flags: list[str] = []
    if pair.pairing == "alias":
        flags.append("filename_alias")
    if image.shape[:2] != mask_bgr.shape[:2]:
        flags.append("dimension_mismatch")
    if mask_diagnostics["unique_colour_count"] == 1:
        flags.append("single_colour_mask")
    foreground = mask_diagnostics["foreground"]
    if foreground["pixels"] == 0:
        flags.append("empty_by_background_inference")
    elif foreground["ratio"] < VERY_LOW_FOREGROUND_RATIO:
        flags.append("very_low_foreground_ratio")
    elif foreground["ratio"] > VERY_HIGH_FOREGROUND_RATIO:
        flags.append("very_high_foreground_ratio")
    if foreground["components_8_connected"] > RAW_COMPONENT_CAPACITY:
        flags.append("over_query_capacity_raw_components")

    return {
        "source_class_folder": pair.source_class_folder,
        "canonical_class": pair.canonical_class,
        "canonical_stem": pair.canonical_stem,
        "image_stem": pair.image_stem,
        "mask_stem": pair.mask_stem,
        "pairing": pair.pairing,
        "image_member": pair.image_member,
        "mask_member": pair.mask_member,
        "image": {
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "bytes": len(image_bytes),
            "shape": image_shape,
        },
        "mask": {
            "sha256": hashlib.sha256(mask_bytes).hexdigest(),
            "bytes": len(mask_bytes),
            "shape": mask_shape,
            **mask_diagnostics,
        },
        "flags": flags,
    }


def _decode(data: bytes, mode: int, *, label: str) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), mode)
    if decoded is None:
        raise ValueError(f"Unreadable image data in ZIP member: {label}")
    return decoded


def _mask_diagnostics(mask_bgr: np.ndarray) -> dict[str, Any]:
    packed = mask_bgr[:, :, 0].astype(np.uint32)
    packed |= mask_bgr[:, :, 1].astype(np.uint32) << 8
    packed |= mask_bgr[:, :, 2].astype(np.uint32) << 16
    colours, counts = np.unique(packed, return_counts=True)
    background_packed = int(colours[int(np.argmax(counts))])
    background = np.asarray(
        (
            background_packed & 0xFF,
            (background_packed >> 8) & 0xFF,
            (background_packed >> 16) & 0xFF,
        ),
        dtype=np.uint8,
    )
    foreground = (packed != background_packed).astype(np.uint8)
    foreground_pixels = int(np.count_nonzero(foreground))
    total_pixels = int(foreground.size)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8,
    )
    component_areas = [
        int(value)
        for value in stats[1:, cv2.CC_STAT_AREA]
    ]
    return {
        "unique_colour_count": int(len(colours)),
        "background_bgr": [int(value) for value in background],
        "foreground": {
            "pixels": foreground_pixels,
            "ratio": foreground_pixels / total_pixels,
            "components_8_connected": int(component_count - 1),
            "component_area": _component_area_summary(component_areas),
        },
    }


def _component_area_summary(areas: list[int]) -> dict[str, int | float | None]:
    if not areas:
        return {
            "min": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    values = np.asarray(areas, dtype=np.int64)
    return {
        "min": int(values.min()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": int(values.max()),
    }


def _build_report(
    *,
    source: Path,
    archive_sha256: str,
    archive_summary: dict[str, int],
    pairing_summary: dict[str, Any],
    pair_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    flag_counts = Counter(
        flag
        for pair in pair_reports
        for flag in pair["flags"]
    )
    classes = [
        _class_summary(folder, pair_reports)
        for folder in CLASS_ORDER
    ]
    mask_integrity_gate = (
        flag_counts["dimension_mismatch"] == 0
        and flag_counts["empty_by_background_inference"] == 0
        and flag_counts["single_colour_mask"] == 0
    )
    totals = {
        "pairs": len(pair_reports),
        "dimension_mismatches": flag_counts["dimension_mismatch"],
        "empty_by_background_inference": (
            flag_counts["empty_by_background_inference"]
        ),
        "single_colour_masks": flag_counts["single_colour_mask"],
        "very_low_foreground_ratio": flag_counts["very_low_foreground_ratio"],
        "very_high_foreground_ratio": flag_counts["very_high_foreground_ratio"],
        "over_query_capacity_raw_components": (
            flag_counts["over_query_capacity_raw_components"]
        ),
        "maximum_raw_components": max(
            pair["mask"]["foreground"]["components_8_connected"]
            for pair in pair_reports
        ),
        "mask_integrity_gate_passed": mask_integrity_gate,
        "instance_definition_frozen": False,
        "training_dataset_ready": False,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "archive": {
            "path": str(source),
            "sha256": archive_sha256,
            "bytes": source.stat().st_size,
            **archive_summary,
        },
        "class_folder_map": dict(CLASS_FOLDER_MAP),
        "pairing": pairing_summary,
        "thresholds": {
            "very_low_foreground_ratio": VERY_LOW_FOREGROUND_RATIO,
            "very_high_foreground_ratio": VERY_HIGH_FOREGROUND_RATIO,
            "raw_component_capacity": RAW_COMPONENT_CAPACITY,
            "background_inference": "most_common_bgr_colour",
        },
        "totals": totals,
        "classes": classes,
        "pairs": pair_reports,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
        },
    }


def _class_summary(
    source_class: str,
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    selected = [
        pair for pair in pairs if pair["source_class_folder"] == source_class
    ]
    flag_counts = Counter(flag for pair in selected for flag in pair["flags"])
    components = [
        pair["mask"]["foreground"]["components_8_connected"]
        for pair in selected
    ]
    return {
        "source_class_folder": source_class,
        "canonical_class": CLASS_FOLDER_MAP[source_class],
        "pairs": len(selected),
        "alias_pairs": sum(pair["pairing"] == "alias" for pair in selected),
        "dimension_mismatches": flag_counts["dimension_mismatch"],
        "empty_by_background_inference": (
            flag_counts["empty_by_background_inference"]
        ),
        "single_colour_masks": flag_counts["single_colour_mask"],
        "maximum_raw_components": max(components, default=0),
    }


def _select_review_pairs(
    pairs: list[dict[str, Any]],
    *,
    samples_per_class: int,
    seed: int,
) -> list[tuple[dict[str, Any], str]]:
    selected: list[tuple[dict[str, Any], str]] = []
    for source_class in CLASS_ORDER:
        available = [
            pair for pair in pairs if pair["source_class_folder"] == source_class
        ]
        ranked = sorted(
            available,
            key=lambda pair: _selection_rank(pair, seed=seed),
        )
        selected.extend(
            (pair, _sample_kind(pair))
            for pair in ranked[:samples_per_class]
        )
    return selected


def _selection_rank(
    pair: dict[str, Any],
    *,
    seed: int,
) -> tuple[int, str]:
    kind = _sample_kind(pair)
    digest = hashlib.sha256(
        (
            f"{seed}|{pair['canonical_class']}|{pair['canonical_stem']}|"
            f"{pair['image_member']}|{pair['mask_member']}"
        ).encode("utf-8")
    ).hexdigest()
    return _DIAGNOSTIC_PRIORITY.index(kind), digest


def _sample_kind(pair: dict[str, Any]) -> str:
    flags = set(pair["flags"])
    for kind in _DIAGNOSTIC_PRIORITY:
        if kind == "typical" or kind in flags:
            return kind
    return "typical"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
