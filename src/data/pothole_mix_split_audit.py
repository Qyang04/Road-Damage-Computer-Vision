"""Audit duplicate and class-support risks before splitting Pothole-Mix."""

from __future__ import annotations

import hashlib
import json
import re
import stat
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import imagehash
from PIL import Image, ImageOps

from src.data.pothole_mix_split_artifacts import publish_split_audit

SCHEMA_VERSION = "1.0"
MODE = "read_only_pothole_mix_candidate_split_feasibility_audit"
PROVENANCE_MODE = (
    "read_only_pothole_mix_candidate_provenance_reconstruction"
)
FINAL_CLASS_ORDER = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)
ORIGINAL_SPLITS = ("training", "validation", "testing")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class _FrozenFile:
    path: Path
    sha256: str
    snapshot: tuple[int, int]


@dataclass(frozen=True)
class _CandidateImage:
    canonical_class: str
    canonical_stem: str
    image_member: str
    image_sha256: str
    original_split: str
    original_subdataset: str
    perceptual_hash: imagehash.ImageHash


def audit_pothole_mix_candidate_splits(
    *,
    selected_archive_path: str | Path,
    selected_archive_sha256: str,
    provenance_report_path: str | Path,
    provenance_report_sha256: str,
    output_dir: str | Path,
    hamming_threshold: int = 5,
    max_previews: int = 100,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Publish a read-only support and perceptual-duplicate audit."""

    archive_path = Path(selected_archive_path).resolve()
    report_path = Path(provenance_report_path).resolve()
    destination = Path(output_dir).resolve()
    archive_hash = _normalized_sha256(
        selected_archive_sha256,
        label="selected_archive_sha256",
    )
    report_hash = _normalized_sha256(
        provenance_report_sha256,
        label="provenance_report_sha256",
    )
    _validate_request(
        archive_path=archive_path,
        report_path=report_path,
        destination=destination,
        hamming_threshold=hamming_threshold,
        max_previews=max_previews,
    )

    frozen_archive = _freeze_file(
        archive_path,
        expected_sha256=archive_hash,
        label="selected archive",
    )
    provenance, frozen_report = _load_frozen_json(report_path)
    if frozen_report.sha256 != report_hash:
        raise ValueError(
            "Provenance report SHA-256 differs: "
            f"expected {report_hash}, observed {frozen_report.sha256}"
        )
    candidates = _validated_candidates(
        provenance,
        archive_sha256=archive_hash,
        archive_bytes=archive_path.stat().st_size,
    )

    try:
        with zipfile.ZipFile(archive_path) as archive:
            archive_members = _validated_archive_members(archive)
            images = _hash_candidate_images(
                archive,
                archive_members=archive_members,
                candidates=candidates,
                progress_callback=progress_callback,
            )
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"Selected archive is not a valid ZIP file: {archive_path}"
        ) from exc

    _assert_frozen_file_unchanged(
        frozen_archive,
        label="selected archive",
    )
    _assert_frozen_file_unchanged(
        frozen_report,
        label="provenance report",
    )

    report = _build_report(
        archive_path=archive_path,
        archive_sha256=archive_hash,
        frozen_report=frozen_report,
        images=images,
        hamming_threshold=hamming_threshold,
        max_previews=max_previews,
    )

    def verify_frozen_inputs() -> None:
        _assert_frozen_file_unchanged(
            frozen_archive,
            label="selected archive",
        )
        _assert_frozen_file_unchanged(
            frozen_report,
            label="provenance report",
        )

    publish_split_audit(
        destination,
        report,
        selected_archive_path=archive_path,
        pre_publish_check=verify_frozen_inputs,
    )
    return report


def _validate_request(
    *,
    archive_path: Path,
    report_path: Path,
    destination: Path,
    hamming_threshold: int,
    max_previews: int,
) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Selected archive does not exist: {archive_path}"
        )
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Provenance report does not exist: {report_path}"
        )
    if destination.exists():
        raise FileExistsError(
            f"Split-audit output directory already exists: {destination}"
        )
    if not isinstance(hamming_threshold, int) or not 0 <= hamming_threshold <= 64:
        raise ValueError("hamming_threshold must be an integer from 0 to 64")
    if not isinstance(max_previews, int) or max_previews < 0:
        raise ValueError("max_previews must be a non-negative integer")


def _normalized_sha256(value: str, *, label: str) -> str:
    normalized = str(value).strip()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            f"{label} must contain 64 lowercase hexadecimal characters"
        )
    return normalized


def _load_frozen_json(path: Path) -> tuple[dict[str, Any], _FrozenFile]:
    before = _file_snapshot(path)
    payload = path.read_bytes()
    after = _file_snapshot(path)
    if before != after:
        raise ValueError("Provenance report changed while it was being read")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Provenance report is not valid JSON: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError("Provenance report must contain a JSON object")
    return value, _FrozenFile(
        path=path,
        sha256=hashlib.sha256(payload).hexdigest(),
        snapshot=after,
    )


def _validated_candidates(
    provenance: dict[str, Any],
    *,
    archive_sha256: str,
    archive_bytes: int,
) -> list[dict[str, Any]]:
    selected_archive = provenance.get("archives", {}).get("selected")
    taxonomy = provenance.get("taxonomy")
    summary = provenance.get("summary")
    algorithm = provenance.get("algorithm")
    raw_candidates = provenance.get("candidates")
    if (
        provenance.get("schema_version") != SCHEMA_VERSION
        or provenance.get("mode") != PROVENANCE_MODE
        or not isinstance(selected_archive, dict)
        or selected_archive.get("sha256") != archive_sha256
        or selected_archive.get("bytes") != archive_bytes
        or not isinstance(taxonomy, dict)
        or tuple(taxonomy.get("class_order", ())) != FINAL_CLASS_ORDER
        or taxonomy.get("class_ids")
        != {
            class_name: index
            for index, class_name in enumerate(FINAL_CLASS_ORDER)
        }
        or not isinstance(summary, dict)
        or summary.get("provenance_gate_passed") is not True
        or summary.get("candidate_ambiguous") != 0
        or summary.get("candidate_unresolved") != 0
        or summary.get("training_dataset_ready") is not False
        or not isinstance(algorithm, dict)
        or algorithm.get("filename_only_matches_accepted") is not False
        or algorithm.get("perceptual_hash_enabled") is not False
        or not isinstance(raw_candidates, list)
        or not raw_candidates
    ):
        raise ValueError(
            "Provenance report identity, taxonomy, or gate status is invalid"
        )
    if (
        summary.get("candidate_pairs") != len(raw_candidates)
        or summary.get("candidate_resolved") != len(raw_candidates)
    ):
        raise ValueError("Provenance candidate counts are inconsistent")

    candidates: list[dict[str, Any]] = []
    seen_members: set[str] = set()
    seen_original_pairs: set[tuple[str, str]] = set()
    for raw in raw_candidates:
        if not isinstance(raw, dict) or raw.get("status") != "resolved":
            raise ValueError("Every provenance candidate must be resolved")
        class_name = raw.get("canonical_class")
        stem = raw.get("canonical_stem")
        selected = raw.get("selected")
        original = raw.get("original")
        if (
            class_name not in FINAL_CLASS_ORDER
            or not isinstance(stem, str)
            or not stem
            or not isinstance(selected, dict)
            or not isinstance(original, dict)
        ):
            raise ValueError("Provenance report contains an invalid candidate")
        image_member = selected.get("image_member")
        image_sha256 = str(selected.get("image_sha256", ""))
        original_image = original.get("image_member")
        original_mask = original.get("mask_member")
        original_split = original.get("split")
        original_subdataset = original.get("subdataset")
        if (
            not isinstance(image_member, str)
            or _unsafe_member(image_member)
        ):
            raise ValueError(
                f"Provenance contains an unsafe selected image member: {image_member}"
            )
        if (
            _SHA256_PATTERN.fullmatch(image_sha256) is None
            or not isinstance(original_image, str)
            or _unsafe_member(original_image)
            or not isinstance(original_mask, str)
            or _unsafe_member(original_mask)
            or original_split not in ORIGINAL_SPLITS
            or not isinstance(original_subdataset, str)
            or not original_subdataset
        ):
            raise ValueError("Provenance report contains an invalid identity")
        original_pair = (original_image, original_mask)
        if image_member in seen_members:
            raise ValueError(
                f"Provenance repeats a selected image member: {image_member}"
            )
        if original_pair in seen_original_pairs:
            raise ValueError("Provenance repeats an original image-mask pair")
        seen_members.add(image_member)
        seen_original_pairs.add(original_pair)
        candidates.append(dict(raw))
    return sorted(
        candidates,
        key=lambda item: (
            FINAL_CLASS_ORDER.index(item["canonical_class"]),
            item["canonical_stem"],
            item["selected"]["image_member"],
        ),
    )


def _validated_archive_members(
    archive: zipfile.ZipFile,
) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    folded: set[str] = set()
    for member in archive.infolist():
        normalized = member.filename.replace("\\", "/")
        mode = member.external_attr >> 16
        if _unsafe_member(normalized):
            raise ValueError(
                f"Selected archive contains an unsafe path: {member.filename}"
            )
        if member.flag_bits & 0x1:
            raise ValueError(
                f"Selected archive contains an encrypted file: {member.filename}"
            )
        if stat.S_ISLNK(mode):
            raise ValueError(
                f"Selected archive contains a symbolic link: {member.filename}"
            )
        if normalized in members or normalized.casefold() in folded:
            raise ValueError(
                f"Selected archive contains a duplicate path: {member.filename}"
            )
        members[normalized] = member
        folded.add(normalized.casefold())
    return members


def _hash_candidate_images(
    archive: zipfile.ZipFile,
    *,
    archive_members: dict[str, zipfile.ZipInfo],
    candidates: list[dict[str, Any]],
    progress_callback: Callable[[str], None] | None,
) -> list[_CandidateImage]:
    images: list[_CandidateImage] = []
    for index, candidate in enumerate(candidates, start=1):
        selected = candidate["selected"]
        original = candidate["original"]
        member_name = selected["image_member"]
        member = archive_members.get(member_name)
        if member is None or member.is_dir():
            raise ValueError(
                f"Selected image member does not exist: {member_name}"
            )
        payload = archive.read(member)
        observed_hash = hashlib.sha256(payload).hexdigest()
        if observed_hash != selected["image_sha256"]:
            raise ValueError(
                f"Selected image member SHA-256 differs: {member_name}"
            )
        try:
            with Image.open(BytesIO(payload)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                perceptual_hash = imagehash.phash(image)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Selected image member is not decodable: {member_name}"
            ) from exc
        images.append(
            _CandidateImage(
                canonical_class=candidate["canonical_class"],
                canonical_stem=candidate["canonical_stem"],
                image_member=member_name,
                image_sha256=selected["image_sha256"],
                original_split=original["split"],
                original_subdataset=original["subdataset"],
                perceptual_hash=perceptual_hash,
            )
        )
        if progress_callback is not None and (
            index == 1 or index % 100 == 0 or index == len(candidates)
        ):
            progress_callback(
                f"hashed {index}/{len(candidates)} candidate images"
            )
    return images


def _build_report(
    *,
    archive_path: Path,
    archive_sha256: str,
    frozen_report: _FrozenFile,
    images: list[_CandidateImage],
    hamming_threshold: int,
    max_previews: int,
) -> dict[str, Any]:
    exact_hash_groups: defaultdict[str, list[_CandidateImage]] = defaultdict(
        list
    )
    for image in images:
        exact_hash_groups[image.image_sha256].append(image)
    exact_duplicates = [
        group for group in exact_hash_groups.values() if len(group) > 1
    ]

    near_pairs: list[dict[str, Any]] = []
    near_edges: list[tuple[int, int]] = []
    for left_index, right_index in combinations(range(len(images)), 2):
        left = images[left_index]
        right = images[right_index]
        if left.image_sha256 == right.image_sha256:
            continue
        distance = left.perceptual_hash - right.perceptual_hash
        if distance > hamming_threshold:
            continue
        near_edges.append((left_index, right_index))
        near_pairs.append(
            {
                "crosses_class": (
                    left.canonical_class != right.canonical_class
                ),
                "crosses_original_split": (
                    left.original_split != right.original_split
                ),
                "hamming_distance": distance,
                "left": _image_record(left),
                "right": _image_record(right),
            }
        )
    near_pairs.sort(
        key=lambda item: (
            item["hamming_distance"],
            item["left"]["canonical_class"],
            item["left"]["canonical_stem"],
            item["right"]["canonical_class"],
            item["right"]["canonical_stem"],
        )
    )
    for index, pair in enumerate(near_pairs):
        pair["preview"] = (
            f"previews/pair_{index + 1:04d}_"
            f"distance_{pair['hamming_distance']}.png"
            if index < max_previews
            else None
        )

    support = {
        class_name: {
            split: 0 for split in ORIGINAL_SPLITS
        }
        for class_name in FINAL_CLASS_ORDER
    }
    for image in images:
        support[image.canonical_class][image.original_split] += 1
    zero_support = [
        {"canonical_class": class_name, "original_split": split}
        for class_name in FINAL_CLASS_ORDER
        for split in ORIGINAL_SPLITS
        if support[class_name][split] == 0
    ]
    clusters = _connected_components(len(images), near_edges)
    cross_split_exact_groups = sum(
        len({image.original_split for image in group}) > 1
        for group in exact_duplicates
    )
    cross_split_near_pairs = sum(
        pair["crosses_original_split"] for pair in near_pairs
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "inputs": {
            "selected_archive": {
                "bytes": archive_path.stat().st_size,
                "path": str(archive_path),
                "sha256": archive_sha256,
            },
            "provenance_report": {
                "path": str(frozen_report.path),
                "sha256": frozen_report.sha256,
            },
        },
        "algorithm": {
            "automatic_duplicate_decisions": False,
            "comparison_scope": "all_candidate_image_pairs",
            "hamming_threshold": hamming_threshold,
            "perceptual_hash": "phash-8x8",
            "review_semantics": (
                "candidate pairs only; human review must freeze groups"
            ),
        },
        "taxonomy": {
            "class_ids": {
                class_name: index
                for index, class_name in enumerate(FINAL_CLASS_ORDER)
            },
            "class_order": list(FINAL_CLASS_ORDER),
        },
        "support": {
            "by_class_and_original_split": support,
            "zero_support": zero_support,
        },
        "summary": {
            "candidate_images": len(images),
            "cross_split_exact_duplicate_groups": cross_split_exact_groups,
            "cross_split_near_duplicate_pairs": cross_split_near_pairs,
            "exact_duplicate_image_groups": len(exact_duplicates),
            "near_duplicate_clusters": len(clusters),
            "near_duplicate_pairs": len(near_pairs),
            "original_split_reuse_ready": False,
            "original_split_support_gate_passed": not zero_support,
            "scene_family_groups_frozen": False,
            "split_construction_ready": False,
            "training_dataset_ready": False,
            "zero_support_cells": len(zero_support),
        },
        "exact_duplicate_groups": [
            [_image_record(image) for image in group]
            for group in exact_duplicates
        ],
        "near_duplicate_clusters": [
            [_image_record(images[index]) for index in cluster]
            for cluster in clusters
        ],
        "near_duplicate_pairs": near_pairs,
        "read_only": {
            "archive_members_extracted": 0,
            "archive_members_rewritten": 0,
            "dataset_outputs_written": 0,
            "images_modified": 0,
            "masks_modified": 0,
            "split_files_written": 0,
        },
    }


def _image_record(image: _CandidateImage) -> dict[str, Any]:
    return {
        "canonical_class": image.canonical_class,
        "canonical_stem": image.canonical_stem,
        "image_member": image.image_member,
        "image_sha256": image.image_sha256,
        "original_split": image.original_split,
        "original_subdataset": image.original_subdataset,
        "perceptual_hash": str(image.perceptual_hash),
    }


def _connected_components(
    image_count: int,
    edges: list[tuple[int, int]],
) -> list[list[int]]:
    parents = list(range(image_count))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left, right in edges:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root
    grouped: defaultdict[int, list[int]] = defaultdict(list)
    involved = {index for edge in edges for index in edge}
    for index in sorted(involved):
        grouped[find(index)].append(index)
    return sorted(
        (members for members in grouped.values() if len(members) > 1),
        key=lambda members: (members[0], len(members)),
    )


def _unsafe_member(value: str) -> bool:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    return (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(part.endswith(":") for part in path.parts)
    )


def _assert_frozen_file_unchanged(
    frozen: _FrozenFile,
    *,
    label: str,
) -> None:
    before = _file_snapshot(frozen.path)
    if before != frozen.snapshot:
        raise ValueError(f"{label} changed during split audit")
    observed_hash = _sha256_file(frozen.path)
    after = _file_snapshot(frozen.path)
    if after != frozen.snapshot or observed_hash != frozen.sha256:
        raise ValueError(f"{label} changed during split audit")


def _freeze_file(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
) -> _FrozenFile:
    before = _file_snapshot(path)
    observed_hash = _sha256_file(path)
    after = _file_snapshot(path)
    if before != after:
        raise ValueError(f"{label} changed while it was being read")
    if observed_hash != expected_sha256:
        raise ValueError(
            f"{label.capitalize()} SHA-256 differs: "
            f"expected {expected_sha256}, observed {observed_hash}"
        )
    return _FrozenFile(
        path=path,
        sha256=expected_sha256,
        snapshot=after,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_snapshot(path: Path) -> tuple[int, int]:
    stat_result = path.stat()
    return stat_result.st_size, stat_result.st_mtime_ns
