"""Atomic artifacts for the read-only Stage-B RDD candidate review."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2  # type: ignore[reportMissingImports]

from src.data.segmentation_gallery import render_ground_truth_preview


def publish_rdd_review_gallery(
    *,
    splits_dir: Path,
    output_dir: Path,
    quarantine_evidence: dict[str, str],
    provenance_evidence: dict[str, str],
    inputs: list[dict[str, Any]],
    candidates: list[Any],
    selected: list[tuple[Any, str]],
    eligible_by_class: dict[str, int],
    eligible_by_split_and_class: list[dict[str, Any]],
    samples_per_class: int,
    seed: int,
) -> dict[str, Any]:
    """Render previews and atomically publish evidence outside the dataset."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        samples = [
            _render_candidate(splits_dir, staging, candidate, sample_kind)
            for candidate, sample_kind in selected
        ]
        manifest = {
            "schema_version": "1.0",
            "mode": "read_only_rdd_candidate_review_gallery",
            "evidence": {
                "r2_provenance": provenance_evidence,
                "r3_quarantine": quarantine_evidence,
            },
            "inputs": inputs,
            "selection": {
                "candidate_reason": (
                    "rdd_non_rectangular_pending_human_review"
                ),
                "diagnostic_only": True,
                "samples_per_class": samples_per_class,
                "seed": seed,
                "strategy": (
                    "class_stratified_split_coverage_then_flag_balance"
                ),
            },
            "eligible_by_class": eligible_by_class,
            "eligible_by_split_and_class": eligible_by_split_and_class,
            "samples": samples,
            "summary": {
                "candidate_annotations": len(candidates),
                "candidate_classes": len(eligible_by_class),
                "previews": len(samples),
                "review_status": "pending",
                "sampled_annotations_authorized_for_retention": 0,
                "training_dataset_ready": False,
                "unsampled_annotations_authorized_for_retention": 0,
            },
            "read_only": {
                "annotations_accepted": 0,
                "annotations_deleted": 0,
                "annotations_rewritten": 0,
                "dataset_outputs_written": 0,
                "images_deleted": 0,
                "images_moved": 0,
            },
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_rdd_review_summary(manifest),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def _render_candidate(
    root: Path,
    staging: Path,
    candidate: Any,
    sample_kind: str,
) -> dict[str, Any]:
    images_dir = (root / candidate.split / "images").resolve()
    image_path = (images_dir / candidate.file_name).resolve()
    if not image_path.is_relative_to(images_dir):
        raise ValueError(f"Selected image escapes split directory: {candidate.file_name}")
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
    label = (
        f"RDD {candidate.category_name} {sample_kind} "
        f"ann={candidate.annotation_id}"
    )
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
    relative_path = _preview_path(candidate, sample_kind)
    preview_path = staging / relative_path
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_bytes(preview_bytes)
    return {
        "split": candidate.split,
        "annotation_id": candidate.annotation_id,
        "image_id": candidate.image_id,
        "file_name": candidate.file_name,
        "category_id": candidate.category_id,
        "category_name": candidate.category_name,
        "source_dataset": "rdd_dataset_11_v2",
        "reason": "rdd_non_rectangular_pending_human_review",
        "geometry_flags": list(candidate.geometry_flags),
        "image_flags": list(candidate.image_flags),
        "evidence_flags": list(candidate.evidence_flags),
        "sample_kind": sample_kind,
        "provenance": candidate.provenance,
        "review_status": "pending",
        "source_image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "preview": relative_path.as_posix(),
        "preview_sha256": hashlib.sha256(preview_bytes).hexdigest(),
    }


def _preview_path(candidate: Any, sample_kind: str) -> Path:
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
        / (
            f"{candidate.split}_image-{candidate.image_id}_"
            f"ann-{candidate.annotation_id}_{digest}.png"
        )
    )


def render_rdd_review_summary(manifest: dict[str, Any]) -> str:
    """Return a human-review index without making an acceptance decision."""

    summary = manifest["summary"]
    lines = [
        "# Stage-B RDD Nonrectangular Candidate Review",
        "",
        "No dataset file was rewritten, moved, quarantined, or deleted.",
        "",
        (
            "These class-stratified previews are diagnostic samples. They do not "
            "authorize retention of sampled or unsampled annotations."
        ),
        "",
        "## Status",
        "",
        f"- Eligible RDD candidates: {summary['candidate_annotations']}",
        f"- Candidate classes: {summary['candidate_classes']}",
        f"- Rendered previews: {summary['previews']}",
        "- Review status: PENDING",
        "- Training dataset ready: NO",
        "",
        "## Eligible Candidates by Class",
        "",
        "| Class | Eligible |",
        "|---|---:|",
    ]
    for category, count in manifest["eligible_by_class"].items():
        lines.append(f"| {_md(category)} | {count} |")
    lines.extend(
        (
            "",
            "## Review Index",
            "",
            "| Class | Split | Annotation | Kind | Flags | Provenance | Preview |",
            "|---|---|---:|---|---|---|---|",
        )
    )
    for sample in manifest["samples"]:
        provenance = sample["provenance"]
        provenance_label = (
            f"{provenance.get('version', 'unknown')}; "
            f"source ann={provenance.get('original_annotation_id')}"
        )
        flags = ", ".join(sample["geometry_flags"] + sample["image_flags"]) or "none"
        lines.append(
            f"| {_md(sample['category_name'])} | {_md(sample['split'])} | "
            f"{sample['annotation_id']} | {_md(sample['sample_kind'])} | "
            f"{_md(flags)} | {_md(provenance_label)} | "
            f"[preview]({sample['preview']}) |"
        )
    lines.extend(
        (
            "",
            "## Evidence Files",
            "",
            "- [manifest.json](manifest.json)",
            "",
        )
    )
    return "\n".join(lines)


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "class"


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
