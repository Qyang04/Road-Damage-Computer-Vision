"""Atomic reports and deterministic review galleries for the Stage-B audit."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2  # type: ignore[reportMissingImports]

from src.data.segmentation_gallery import render_ground_truth_preview
from src.data.stage_b_mask_audit import GalleryCandidate

MANIFEST_SCHEMA_VERSION = "1.1"
MAX_UNFLAGGED_RESERVATION_PER_CLASS = 4
_INVALID_CODES = {
    "invalid_bbox",
    "non_finite_coordinate",
    "non_numeric_coordinate",
    "odd_coordinate_count",
    "out_of_frame_coordinate",
    "self_intersecting_polygon",
    "too_few_vertices",
    "zero_area_polygon",
}


def publish_stage_b_mask_audit(
    *,
    splits_dir: Path,
    output_dir: Path,
    report: dict[str, Any],
    candidates: list[GalleryCandidate],
    samples_per_class: int,
    seed: int,
) -> dict[str, Any]:
    """Atomically publish the report, review manifest, summary, and previews."""

    root = splits_dir.resolve()
    destination = output_dir.resolve()
    _validate_destination(root, destination, samples_per_class=samples_per_class)
    selected, unavailable = _select_candidates(
        report,
        candidates,
        samples_per_class=samples_per_class,
        seed=seed,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        samples = [
            _render_candidate(root, staging, candidate, sample_kind)
            for candidate, sample_kind in selected
        ]
        report_bytes = _format_json(report).encode("utf-8")
        manifest = _build_manifest(
            report_bytes=report_bytes,
            report=report,
            samples=samples,
            unavailable=unavailable,
            samples_per_class=samples_per_class,
            seed=seed,
        )
        (staging / "audit_report.json").write_bytes(report_bytes)
        (staging / "manifest.json").write_text(
            _format_json(manifest),
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            format_stage_b_audit_markdown(report, manifest),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def format_stage_b_audit_markdown(
    report: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Return a deterministic human-review index without a quality verdict."""

    totals = report["totals"]
    provenance = report["provenance"]
    lines = [
        "# Stage-B Instance-Mask Audit",
        "",
        (
            "This is diagnostic evidence only. No annotation was accepted, "
            "rejected, rewritten, or deleted."
        ),
        "",
        "## Dataset Summary",
        "",
        f"- Images: {totals['images']}",
        f"- Annotations: {totals['annotations']}",
        f"- Zero-instance images: {totals['zero_instance_images']}",
        f"- Exact bbox rectangles: {totals['exact_bbox_rectangles']}",
        f"- Near bbox rectangles: {totals['near_bbox_rectangles']}",
        f"- Four-vertex annotations: {totals['four_vertex_annotations']}",
        f"- Invalid polygon annotations: {totals['invalid_polygon_annotations']}",
        f"- RLE annotations not decoded: {totals['rle_annotations']}",
        f"- Missing image files: {totals['missing_image_files']}",
        "",
        "## Split Summary",
        "",
        "| Split | Images | Annotations | Zero-instance | Max instances | Over query capacity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in report["splits"]:
        lines.append(
            f"| {_md(split['split'])} | {split['images']} | "
            f"{split['annotations']} | {split['zero_instance_images']} | "
            f"{split['instances_per_image']['max']} | "
            f"{len(split['images_over_query_capacity'])} |"
        )

    lines.extend(
        (
            "",
            "## Per-Class Geometry",
            "",
            (
                "| Class | Annotations | Exact rectangles | Near rectangles | "
                "Four vertices | Low coverage | Invalid | RLE |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for item in report["classes"]:
        lines.append(
            f"| {_md(item['category_name'])} | {item['annotations']} | "
            f"{item['exact_bbox_rectangles']} | {item['near_bbox_rectangles']} | "
            f"{item['four_vertex_annotations']} | "
            f"{item['low_coverage_annotations']} | "
            f"{item['invalid_polygon_annotations']} | {item['rle_annotations']} |"
        )

    lines.extend(
        (
            "",
            "## Provenance Coverage",
            "",
            (
                f"- Images with recognized provenance: "
                f"{provenance['image_records_with_provenance']} / {totals['images']}"
            ),
            (
                f"- Annotations with recognized provenance: "
                f"{provenance['annotation_records_with_provenance']} / "
                f"{totals['annotations']}"
            ),
            (
                "- Recognized keys: "
                + ", ".join(f"`{key}`" for key in provenance["recognized_keys"])
            ),
            "",
            "## Query-Capacity Findings",
            "",
        )
    )
    dense_rows = [
        (split["split"], item)
        for split in report["splits"]
        for item in split["images_over_query_capacity"]
    ]
    if dense_rows:
        lines.extend(
            (
                "| Split | Image ID | File | Instances |",
                "|---|---:|---|---:|",
            )
        )
        for split, item in dense_rows:
            lines.append(
                f"| {_md(split)} | {item['image_id']} | "
                f"`{_md(item['file_name'])}` | {item['instances']} |"
            )
    else:
        lines.append("No image exceeds the configured query capacity.")

    lines.extend(("", "## Image Findings", ""))
    if report["suspicious_images"]:
        lines.extend(
            (
                "| Split | Image ID | File | Instances | Flags |",
                "|---|---:|---|---:|---|",
            )
        )
        for item in report["suspicious_images"]:
            lines.append(
                f"| {_md(item['split'])} | {item['image_id']} | "
                f"`{_md(item['file_name'])}` | {item['instances']} | "
                f"{_md(', '.join(item['codes']))} |"
            )
    else:
        lines.append("No missing, zero-instance, or over-capacity image was found.")

    lines.extend(("", "## Per-Class Review Galleries", ""))
    samples_by_class: dict[tuple[Any, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in manifest["samples"]:
        samples_by_class[(sample["category_id"], sample["category_name"])].append(
            sample
        )
    unavailable = {
        (item["category_id"], item["category_name"]): item
        for item in manifest["unavailable"]
    }
    for item in report["classes"]:
        key = (item["category_id"], item["category_name"])
        lines.extend((f"### {_md(item['category_name'])}", ""))
        samples = samples_by_class.get(key, [])
        if not samples:
            reason = unavailable.get(key, {}).get("reason", "no selected preview")
            lines.extend((f"No preview available: {_md(reason)}.", ""))
            continue
        lines.extend(
            (
                "| Kind | Split | Annotation | Coverage | Flags | Preview |",
                "|---|---|---:|---:|---|---|",
            )
        )
        for sample in samples:
            coverage = (
                "n/a"
                if sample["coverage_ratio"] is None
                else f"{sample['coverage_ratio']:.3f}"
            )
            flags = ", ".join(sample["codes"]) or "none"
            lines.append(
                f"| {_md(sample['sample_kind'])} | {_md(sample['split'])} | "
                f"{sample['annotation_id']} | {coverage} | {_md(flags)} | "
                f"[preview]({sample['preview']}) |"
            )
        lines.append("")

    lines.extend(
        (
            "## Evidence Files",
            "",
            "- [audit_report.json](audit_report.json)",
            "- [manifest.json](manifest.json)",
            "",
        )
    )
    return "\n".join(lines)


def _select_candidates(
    report: dict[str, Any],
    candidates: list[GalleryCandidate],
    *,
    samples_per_class: int,
    seed: int,
) -> tuple[list[tuple[GalleryCandidate, str]], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, str], list[GalleryCandidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[(candidate.category_id, candidate.category_name)].append(candidate)

    selected: list[tuple[GalleryCandidate, str]] = []
    unavailable: list[dict[str, Any]] = []
    for item in report["classes"]:
        key = (item["category_id"], item["category_name"])
        available = grouped.get(key, [])
        if not available:
            unavailable.append(
                {
                    "category_id": key[0],
                    "category_name": key[1],
                    "reason": "no_renderable_polygon_annotation",
                }
            )
            continue
        selected.extend(
            _select_class_candidates(
                available,
                samples_per_class=samples_per_class,
                seed=seed,
            )
        )
    return selected, unavailable


def _select_class_candidates(
    available: list[GalleryCandidate],
    *,
    samples_per_class: int,
    seed: int,
) -> list[tuple[GalleryCandidate, str]]:
    """Balance diagnostic evidence while reserving unflagged candidates."""

    unflagged = [
        candidate
        for candidate in available
        if _sample_kind(candidate) == "unflagged_non_rectangular"
    ]
    unflagged_quota = min(
        len(unflagged),
        MAX_UNFLAGGED_RESERVATION_PER_CLASS,
        max(1, samples_per_class // 3),
    )
    reserved = _select_unflagged_across_splits(
        unflagged,
        limit=unflagged_quota,
        seed=seed,
    )
    selected_keys = {_candidate_key(candidate) for candidate in reserved}
    diagnostic_limit = samples_per_class - len(reserved)
    diagnostics = _select_balanced_diagnostics(
        available,
        selected_keys=selected_keys,
        limit=diagnostic_limit,
        seed=seed,
    )
    selected_keys.update(_candidate_key(candidate) for candidate, _ in diagnostics)

    selected: list[tuple[GalleryCandidate, str]] = [
        *diagnostics,
        *[(candidate, "unflagged_non_rectangular") for candidate in reserved],
    ]
    remaining = samples_per_class - len(selected)
    if remaining <= 0:
        return selected

    ranked = sorted(
        available,
        key=lambda candidate: _selection_rank(candidate, seed=seed),
    )
    for candidate in ranked:
        key = _candidate_key(candidate)
        if key in selected_keys:
            continue
        selected.append((candidate, _sample_kind(candidate)))
        selected_keys.add(key)
        if len(selected) == samples_per_class:
            break
    return selected


def _select_unflagged_across_splits(
    candidates: list[GalleryCandidate],
    *,
    limit: int,
    seed: int,
) -> list[GalleryCandidate]:
    """Choose deterministic unflagged examples with split coverage first."""

    if limit <= 0:
        return []
    ranked = sorted(
        candidates,
        key=lambda candidate: _selection_rank(candidate, seed=seed),
    )
    split_order = [
        *[
            split
            for split in ("train", "val", "test")
            if any(candidate.split == split for candidate in ranked)
        ],
        *sorted(
            {
                candidate.split
                for candidate in ranked
                if candidate.split not in {"train", "val", "test"}
            }
        ),
    ]
    selected: list[GalleryCandidate] = []
    selected_keys: set[tuple[str, str, str, str]] = set()
    for split in split_order:
        candidate = next(
            (
                item
                for item in ranked
                if item.split == split and _candidate_key(item) not in selected_keys
            ),
            None,
        )
        if candidate is None:
            continue
        selected.append(candidate)
        selected_keys.add(_candidate_key(candidate))
        if len(selected) == limit:
            return selected

    for candidate in ranked:
        key = _candidate_key(candidate)
        if key in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(key)
        if len(selected) == limit:
            break
    return selected


def _select_balanced_diagnostics(
    candidates: list[GalleryCandidate],
    *,
    selected_keys: set[tuple[str, str, str, str]],
    limit: int,
    seed: int,
) -> list[tuple[GalleryCandidate, str]]:
    """Round-robin across issue kinds instead of exhausting one kind first."""

    if limit <= 0:
        return []
    bucket_kinds = (
        "exact_bbox_rectangle",
        "near_bbox_rectangle",
        "invalid_geometry",
        "low_bbox_coverage",
        "high_instance_image",
        "multipart_segmentation",
        "four_vertex_polygon",
    )
    buckets = {
        kind: sorted(
            (candidate for candidate in candidates if _matches_bucket(candidate, kind)),
            key=lambda candidate: _selection_rank(candidate, seed=seed),
        )
        for kind in bucket_kinds
    }
    offsets = {kind: 0 for kind in bucket_kinds}
    selected: list[tuple[GalleryCandidate, str]] = []
    used_keys = set(selected_keys)
    while len(selected) < limit:
        made_progress = False
        for kind in bucket_kinds:
            bucket = buckets[kind]
            while offsets[kind] < len(bucket):
                candidate = bucket[offsets[kind]]
                offsets[kind] += 1
                key = _candidate_key(candidate)
                if key in used_keys:
                    continue
                selected.append((candidate, kind))
                used_keys.add(key)
                made_progress = True
                break
            if len(selected) == limit:
                return selected
        if not made_progress:
            break
    return selected


def _matches_bucket(candidate: GalleryCandidate, kind: str) -> bool:
    codes = set(candidate.codes)
    if kind == "exact_bbox_rectangle":
        return "exact_bbox_rectangle" in codes
    if kind == "near_bbox_rectangle":
        return "near_bbox_rectangle" in codes
    if kind == "invalid_geometry":
        return bool(codes & _INVALID_CODES)
    if kind == "low_bbox_coverage":
        return "low_bbox_coverage" in codes
    if kind == "high_instance_image":
        return candidate.instances_in_image > 100
    if kind == "multipart_segmentation":
        return "multipart_segmentation" in codes
    if kind == "four_vertex_polygon":
        return (
            "four_vertex_polygon" in codes
            and "exact_bbox_rectangle" not in codes
            and "near_bbox_rectangle" not in codes
        )
    raise ValueError(f"Unsupported gallery bucket: {kind}")


def _candidate_key(candidate: GalleryCandidate) -> tuple[str, str, str, str]:
    return (
        candidate.split,
        str(candidate.category_id),
        str(candidate.image_id),
        str(candidate.annotation_id),
    )


def _selection_rank(
    candidate: GalleryCandidate,
    *,
    seed: int,
) -> tuple[int, int, str]:
    kind = _sample_kind(candidate)
    priority = {
        "exact_bbox_rectangle": 0,
        "near_bbox_rectangle": 1,
        "invalid_geometry": 2,
        "low_bbox_coverage": 3,
        "multipart_segmentation": 4,
        "high_instance_image": 5,
        "four_vertex_polygon": 6,
        "unflagged_non_rectangular": 7,
    }[kind]
    digest = hashlib.sha256(
        (
            f"{seed}|{candidate.split}|{candidate.category_id}|"
            f"{candidate.image_id}|{candidate.annotation_id}"
        ).encode("utf-8")
    ).hexdigest()
    return priority, -candidate.instances_in_image, digest


def _sample_kind(candidate: GalleryCandidate) -> str:
    codes = set(candidate.codes)
    if "exact_bbox_rectangle" in codes:
        return "exact_bbox_rectangle"
    if "near_bbox_rectangle" in codes:
        return "near_bbox_rectangle"
    if codes & _INVALID_CODES:
        return "invalid_geometry"
    if "low_bbox_coverage" in codes:
        return "low_bbox_coverage"
    if "multipart_segmentation" in codes:
        return "multipart_segmentation"
    if candidate.instances_in_image > 100:
        return "high_instance_image"
    if "four_vertex_polygon" in codes:
        return "four_vertex_polygon"
    return "unflagged_non_rectangular"


def _render_candidate(
    root: Path,
    staging: Path,
    candidate: GalleryCandidate,
    sample_kind: str,
) -> dict[str, Any]:
    images_dir = (root / candidate.split / "images").resolve()
    image_path = (images_dir / candidate.file_name).resolve()
    if not image_path.is_relative_to(images_dir):
        raise ValueError(
            f"Selected image escapes split directory: {candidate.file_name}"
        )
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing selected image: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable selected image: {image_path}")
    height, width = image.shape[:2]
    if (width, height) != (candidate.image_width, candidate.image_height):
        raise ValueError(
            f"Image dimensions disagree with COCO metadata: {candidate.file_name}"
        )

    label = f"{candidate.category_name} {sample_kind} ann={candidate.annotation_id}"
    preview = render_ground_truth_preview(
        image,
        candidate.annotation,
        label=label,
    )
    encoded, buffer = cv2.imencode(
        ".png",
        preview,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not encoded:
        raise OSError(f"Failed to encode preview for {candidate.file_name}")
    preview_bytes = buffer.tobytes()
    relative_preview = _preview_path(candidate, sample_kind)
    preview_path = staging / relative_preview
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_bytes(preview_bytes)
    return {
        "split": candidate.split,
        "category_id": candidate.category_id,
        "category_name": candidate.category_name,
        "annotation_id": candidate.annotation_id,
        "image_id": candidate.image_id,
        "file_name": candidate.file_name,
        "sample_kind": sample_kind,
        "codes": list(candidate.codes),
        "coverage_ratio": candidate.coverage_ratio,
        "canonical_vertex_count": candidate.canonical_vertex_count,
        "instances_in_image": candidate.instances_in_image,
        "source_image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "preview": relative_preview.as_posix(),
        "preview_sha256": hashlib.sha256(preview_bytes).hexdigest(),
    }


def _preview_path(candidate: GalleryCandidate, sample_kind: str) -> Path:
    class_slug = _slug(candidate.category_name)
    digest = hashlib.sha256(
        (
            f"{candidate.split}|{candidate.category_id}|{candidate.image_id}|"
            f"{candidate.annotation_id}|{sample_kind}"
        ).encode("utf-8")
    ).hexdigest()[:12]
    return (
        Path("galleries")
        / class_slug
        / sample_kind
        / f"{candidate.split}_image-{candidate.image_id}_ann-{candidate.annotation_id}_{digest}.png"
    )


def _build_manifest(
    *,
    report_bytes: bytes,
    report: dict[str, Any],
    samples: list[dict[str, Any]],
    unavailable: list[dict[str, Any]],
    samples_per_class: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "audit": {
            "path": "audit_report.json",
            "sha256": hashlib.sha256(report_bytes).hexdigest(),
        },
        "selection": {
            "samples_per_class": samples_per_class,
            "seed": seed,
            "diagnostic_only": True,
            "strategy": "balanced-diagnostics-with-unflagged-reservation",
            "max_unflagged_reservation_per_class": (
                MAX_UNFLAGGED_RESERVATION_PER_CLASS
            ),
        },
        "samples": samples,
        "unavailable": unavailable,
        "summary": {
            "classes": len(report["classes"]),
            "previews": len(samples),
            "unavailable": len(unavailable),
        },
    }


def _validate_destination(
    root: Path,
    destination: Path,
    *,
    samples_per_class: int,
) -> None:
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive")
    if destination == root or destination.is_relative_to(root):
        raise ValueError(
            f"Audit output directory must not be inside the dataset: {destination}"
        )
    if destination.exists():
        raise FileExistsError(
            f"Audit output directory already exists; choose a new path: {destination}"
        )


def _slug(value: str) -> str:
    normalized = "".join(
        character.lower() if character.isalnum() else "-" for character in value
    )
    normalized = "-".join(part for part in normalized.split("-") if part)
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{normalized or 'class'}-{digest}"


def _format_json(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
