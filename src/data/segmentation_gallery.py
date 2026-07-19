"""Deterministic ground-truth previews for audited raw COCO segmentations.

The gallery is diagnostic only. It verifies the supplied audit against the raw
COCO bytes, selects a small reproducible sample, and never edits annotations or
source images.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2  # type: ignore[reportMissingImports]
import numpy as np
from shapely.ops import unary_union  # type: ignore[reportMissingModuleSource]

from src.data.segmentation_quality import (
    RECTANGLE_TOLERANCE,
    _analyze_polygon,
    _image_dimensions,
    _index_records,
    _load_coco,
    _valid_bbox,
    audit_raw_annotations,
    find_raw_annotation_files,
    format_audit_json,
)

GALLERY_SCHEMA_VERSION = "1.0"
GALLERY_ALGORITHM_VERSION = "gallery-v1"
HIGH_COVERAGE_MIN = 0.9
SAMPLE_KINDS = ("high_coverage", "irregular_candidate")
MASK_COLOUR = np.array([0, 0, 255], dtype=np.uint8)
BOX_COLOUR = (0, 255, 255)

GroupKey = tuple[str, str, Any, str]


@dataclass(frozen=True)
class _Candidate:
    source: str
    split: str
    category_id: Any
    category_name: str
    input_path: str
    annotation_index: int
    annotation_id: Any
    image_id: Any
    source_image: str
    image_width: float
    image_height: float
    segmentation: tuple[tuple[tuple[float, float], ...], ...]
    bbox: tuple[float, float, float, float]
    coverage_ratio: float
    canonical_vertex_count: int
    exact_bbox_rectangle: bool

    @property
    def group_key(self) -> GroupKey:
        return self.source, self.split, self.category_id, self.category_name


def generate_ground_truth_gallery(
    raw_dir: str | Path,
    audit_json_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Verify an audit and atomically publish deterministic GT previews."""

    raw_root = Path(raw_dir).resolve()
    audit_path = Path(audit_json_path).resolve()
    destination = Path(output_dir).resolve()
    _validate_output_path(raw_root, destination)

    audit_bytes = audit_path.read_bytes()
    audit = _load_audit(audit_bytes, audit_path)
    raw_inputs = _verify_audit_inputs(raw_root, audit)
    fresh_audit = audit_raw_annotations(raw_root)
    if audit != fresh_audit:
        raise ValueError(
            "Supplied segmentation audit does not match a fresh audit of the raw COCO inputs"
        )
    audit = fresh_audit
    canonical_audit_bytes = format_audit_json(audit).encode("utf-8")
    candidates = _collect_candidates(raw_root, raw_inputs, audit)
    selected, unavailable = _select_candidates(audit, candidates)

    parent_created = not destination.parent.exists()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        samples = [
            _render_candidate(raw_root, staging, candidate, sample_kind)
            for candidate, sample_kind in selected
        ]
        manifest = _build_manifest(
            audit,
            audit_bytes=canonical_audit_bytes,
            samples=samples,
            unavailable=unavailable,
        )
        (staging / "manifest.json").write_text(
            _format_json(manifest),
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            format_gallery_markdown(audit, manifest),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        if parent_created and destination.parent.exists():
            try:
                destination.parent.rmdir()
            except OSError:
                pass
        raise
    return manifest


def render_ground_truth_preview(
    image_bgr: np.ndarray,
    annotation: dict[str, Any],
    *,
    label: str,
) -> np.ndarray:
    """Return a side-by-side original and selected-GT overlay preview."""

    original = image_bgr.copy()
    annotated = image_bgr.copy()
    overlay = annotated.copy()
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        raise ValueError("Selected annotation has no polygon segmentation")

    polygon_arrays: list[np.ndarray] = []
    for component in segmentation:
        if not isinstance(component, list) or len(component) < 6 or len(component) % 2:
            raise ValueError(
                "Selected annotation contains an invalid polygon component"
            )
        coordinates = np.asarray(component, dtype=np.float64).reshape(-1, 2)
        polygon_arrays.append(np.rint(coordinates).astype(np.int32))
    cv2.fillPoly(overlay, polygon_arrays, color=tuple(int(v) for v in MASK_COLOUR))
    annotated = cv2.addWeighted(overlay, 0.45, annotated, 0.55, 0.0)

    bbox = annotation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError("Selected annotation has no valid bbox")
    x, y, width, height = (float(value) for value in bbox)
    cv2.rectangle(
        annotated,
        (int(round(x)), int(round(y))),
        (int(round(x + width)), int(round(y + height))),
        BOX_COLOUR,
        1,
    )
    cv2.putText(
        annotated,
        label,
        (3, 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        BOX_COLOUR,
        1,
        cv2.LINE_AA,
    )
    return np.concatenate((original, annotated), axis=1)


def format_gallery_markdown(audit: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Format a concise deterministic review index without a quality verdict."""

    totals = audit["totals"]
    canonical_four = int(totals["canonical_vertex_histogram"].get("4", 0))
    coverage_high = int(totals["coverage_histogram"].get("[0.9,1.0]", 0)) + int(
        totals["coverage_histogram"].get("(1.0,inf)", 0)
    )
    lines = [
        "# Segmentation Source Ground-Truth Review",
        "",
        (
            "This gallery is diagnostic evidence only. No source or annotation is "
            "accepted or rejected by this report."
        ),
        "",
        "The previews include the current raw test splits for source-label auditing. "
        "A corrected dataset must receive a newly locked final test split.",
        "",
        "## Audit and sampling",
        "",
        f"- Audit SHA-256: `{manifest['audit']['sha256']}`",
        f"- Gallery algorithm: `{GALLERY_ALGORITHM_VERSION}`",
        "- One high-coverage and one irregular candidate at most per source/split/class.",
        "- RLE masks are excluded because the source audit does not decode RLE geometry.",
        "- Selection is SHA-256 ranked and contains no timestamps or random state.",
        "",
        "| Audit measure | Count |",
        "|---|---:|",
        f"| Annotations | {int(totals['annotations'])} |",
        f"| Canonical four-vertex polygons | {canonical_four} |",
        f"| Coverage ratio >= 0.9 | {coverage_high} |",
        f"| Exact recorded-bbox rectangles | {int(totals['exact_bbox_rectangles'])} |",
        f"| RLE annotations excluded | {int(totals['rle_annotations'])} |",
        "",
        "## Review index",
        "",
        "| Source | Split | Class | Annotations | Exact rectangles | High coverage | Irregular |",
        "|---|---|---|---:|---:|---|---|",
    ]
    sample_map = {
        _manifest_group_key(sample): sample["preview"] for sample in manifest["samples"]
    }
    for group in audit["groups"]:
        metrics = group["metrics"]
        common = (
            str(group["source"]),
            str(group["split"]),
            group["category_id"],
            str(group["category_name"]),
        )
        high_path = sample_map.get((*common, "high_coverage"))
        irregular_path = sample_map.get((*common, "irregular_candidate"))
        lines.append(
            "| "
            + " | ".join(
                (
                    _markdown_text(common[0]),
                    _markdown_text(common[1]),
                    _markdown_text(common[3]),
                    str(int(metrics["annotations"])),
                    str(int(metrics["exact_bbox_rectangles"])),
                    _markdown_link(high_path),
                    _markdown_link(irregular_path),
                )
            )
            + " |"
        )
    lines.extend(("", "Machine-readable evidence: [manifest.json](manifest.json)", ""))
    return "\n".join(lines)


def _validate_output_path(raw_root: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    if destination == raw_root or destination.is_relative_to(raw_root):
        raise ValueError(
            f"Output directory cannot be inside the raw dataset directory: {destination}"
        )


def _load_audit(audit_bytes: bytes, audit_path: Path) -> dict[str, Any]:
    try:
        audit = json.loads(audit_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid audit JSON in {audit_path}: {exc}") from exc
    if not isinstance(audit, dict) or audit.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported segmentation audit schema in {audit_path}")
    for key in ("inputs", "groups", "findings", "totals"):
        expected_type = dict if key == "totals" else list
        if not isinstance(audit.get(key), expected_type):
            raise ValueError(f"Audit field {key!r} has an invalid type in {audit_path}")
    return audit


def _verify_audit_inputs(raw_root: Path, audit: dict[str, Any]) -> tuple[Path, ...]:
    annotation_files = find_raw_annotation_files(raw_root)
    actual = {path.relative_to(raw_root).as_posix(): path for path in annotation_files}
    expected_entries = audit["inputs"]
    expected = {
        str(entry.get("path")): entry
        for entry in expected_entries
        if isinstance(entry, dict)
    }
    if len(expected) != len(expected_entries) or set(actual) != set(expected):
        raise ValueError(
            "Raw COCO file set differs from the supplied segmentation audit"
        )
    for relative_path, path in actual.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected[relative_path].get("sha256"):
            raise ValueError(
                f"SHA-256 mismatch for audited COCO input: {relative_path}"
            )
    return tuple(actual[path] for path in sorted(actual))


def _collect_candidates(
    raw_root: Path,
    annotation_files: tuple[Path, ...],
    audit: dict[str, Any],
) -> dict[GroupKey, list[_Candidate]]:
    blocking = {
        (str(finding.get("input_path")), finding.get("annotation_index"))
        for finding in audit["findings"]
        if isinstance(finding, dict) and finding.get("code") != "exact_bbox_rectangle"
    }
    exact = {
        (str(finding.get("input_path")), finding.get("annotation_index"))
        for finding in audit["findings"]
        if isinstance(finding, dict) and finding.get("code") == "exact_bbox_rectangle"
    }
    candidates: dict[GroupKey, list[_Candidate]] = {}
    for annotation_path in annotation_files:
        relative_path = annotation_path.relative_to(raw_root).as_posix()
        parts = annotation_path.relative_to(raw_root).parts
        source, split = parts[0], "/".join(parts[1:-1])
        coco = _load_coco(annotation_path.read_bytes(), annotation_path)
        images = _index_records(coco["images"], "images")
        category_records = _index_records(coco["categories"], "categories")
        categories = {
            category_id: str(record.get("name", category_id))
            for category_id, record in category_records.items()
        }
        for annotation_index, annotation in enumerate(coco["annotations"]):
            if (relative_path, annotation_index) in blocking:
                continue
            candidate = _make_candidate(
                annotation,
                annotation_index=annotation_index,
                input_path=relative_path,
                source=source,
                split=split,
                images=images,
                categories=categories,
                exact_bbox_rectangle=(relative_path, annotation_index) in exact,
            )
            if candidate is not None:
                candidates.setdefault(candidate.group_key, []).append(candidate)
    return candidates


def _make_candidate(
    annotation: Any,
    *,
    annotation_index: int,
    input_path: str,
    source: str,
    split: str,
    images: dict[Any, dict],
    categories: dict[Any, str],
    exact_bbox_rectangle: bool,
) -> _Candidate | None:
    if not isinstance(annotation, dict):
        return None
    image = images.get(annotation.get("image_id"))
    category_id = annotation.get("category_id")
    if image is None or category_id not in categories:
        return None
    width, height = _image_dimensions(image)
    bbox = _valid_bbox(annotation.get("bbox"))
    segmentation = annotation.get("segmentation")
    if (
        width is None
        or height is None
        or bbox is None
        or not isinstance(segmentation, list)
    ):
        return None

    components: list[tuple[tuple[float, float], ...]] = []
    shapes = []
    for component in segmentation:
        observation = _analyze_polygon(
            component,
            width=width,
            height=height,
            tolerance=RECTANGLE_TOLERANCE,
        )
        if observation["codes"] or observation["shape"] is None:
            return None
        components.append(observation["points"])
        shapes.append(observation["shape"])
    if not shapes:
        return None
    source_image = image.get("file_name")
    if not isinstance(source_image, str) or not source_image:
        raise ValueError(
            f"Invalid image file_name for image {annotation.get('image_id')!r}"
        )
    coverage = float(unary_union(shapes).area / (bbox[2] * bbox[3]))
    if not math.isfinite(coverage):
        return None
    return _Candidate(
        source=source,
        split=split,
        category_id=category_id,
        category_name=categories[category_id],
        input_path=input_path,
        annotation_index=annotation_index,
        annotation_id=annotation.get("id"),
        image_id=annotation.get("image_id"),
        source_image=source_image,
        image_width=width,
        image_height=height,
        segmentation=tuple(components),
        bbox=bbox,
        coverage_ratio=coverage,
        canonical_vertex_count=sum(len(component) for component in components),
        exact_bbox_rectangle=exact_bbox_rectangle,
    )


def _select_candidates(
    audit: dict[str, Any],
    candidates: dict[GroupKey, list[_Candidate]],
) -> tuple[list[tuple[_Candidate, str]], list[dict[str, Any]]]:
    selected: list[tuple[_Candidate, str]] = []
    unavailable: list[dict[str, Any]] = []
    groups = [_audit_group_key(group) for group in audit["groups"]]
    for group_key in sorted(groups, key=_group_sort_key):
        group_candidates = candidates.get(group_key, [])
        high = [
            candidate
            for candidate in group_candidates
            if candidate.coverage_ratio >= HIGH_COVERAGE_MIN
        ]
        exact_high = [candidate for candidate in high if candidate.exact_bbox_rectangle]
        irregular = [
            candidate
            for candidate in group_candidates
            if candidate.coverage_ratio < HIGH_COVERAGE_MIN
            and not candidate.exact_bbox_rectangle
        ]
        for sample_kind, pool in (
            ("high_coverage", exact_high or high),
            ("irregular_candidate", irregular),
        ):
            if pool:
                selected.append(
                    (min(pool, key=lambda item: _rank(item, sample_kind)), sample_kind)
                )
            else:
                unavailable.append(
                    {
                        "source": group_key[0],
                        "split": group_key[1],
                        "category_id": group_key[2],
                        "category_name": group_key[3],
                        "sample_kind": sample_kind,
                        "reason": "no_eligible_candidate",
                    }
                )
    return selected, unavailable


def _render_candidate(
    raw_root: Path,
    staging: Path,
    candidate: _Candidate,
    sample_kind: str,
) -> dict[str, Any]:
    split_dir = (raw_root / Path(candidate.input_path).parent).resolve()
    image_path = (split_dir / candidate.source_image).resolve()
    if not image_path.is_relative_to(split_dir):
        raise ValueError(
            f"Selected source image escapes its COCO split directory: {candidate.source_image}"
        )
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Missing selected source image: {(Path(candidate.input_path).parent / candidate.source_image).as_posix()}"
        )
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable selected source image: {candidate.source_image}")
    actual_height, actual_width = image.shape[:2]
    if actual_width != candidate.image_width or actual_height != candidate.image_height:
        raise ValueError(
            "Selected source image dimensions differ from COCO metadata: "
            f"{candidate.source_image}"
        )

    sample_hash = _rank(candidate, sample_kind)
    preview_path = _preview_path(candidate, sample_kind, sample_hash)
    absolute_preview = staging / preview_path
    absolute_preview.parent.mkdir(parents=True, exist_ok=True)
    annotation = {
        "segmentation": [
            [coordinate for point in component for coordinate in point]
            for component in candidate.segmentation
        ],
        "bbox": list(candidate.bbox),
    }
    label = (
        f"{candidate.category_name} {sample_kind} "
        f"coverage={candidate.coverage_ratio:.3f} ann={candidate.annotation_id}"
    )
    preview = render_ground_truth_preview(image, annotation, label=label)
    encoded, preview_buffer = cv2.imencode(
        ".png",
        preview,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not encoded:
        raise OSError(f"Failed to write preview: {absolute_preview}")
    preview_bytes = preview_buffer.tobytes()
    absolute_preview.write_bytes(preview_bytes)
    source_relative = image_path.relative_to(raw_root).as_posix()
    return {
        "source": candidate.source,
        "split": candidate.split,
        "category_id": candidate.category_id,
        "category_name": candidate.category_name,
        "sample_kind": sample_kind,
        "input_path": candidate.input_path,
        "annotation_index": candidate.annotation_index,
        "annotation_id": candidate.annotation_id,
        "image_id": candidate.image_id,
        "source_image": source_relative,
        "source_image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "coverage_ratio": candidate.coverage_ratio,
        "canonical_vertex_count": candidate.canonical_vertex_count,
        "exact_bbox_rectangle": candidate.exact_bbox_rectangle,
        "sample_sha256": sample_hash,
        "preview": preview_path.as_posix(),
        "preview_sha256": hashlib.sha256(preview_bytes).hexdigest(),
    }


def _build_manifest(
    audit: dict[str, Any],
    *,
    audit_bytes: bytes,
    samples: list[dict[str, Any]],
    unavailable: list[dict[str, Any]],
) -> dict[str, Any]:
    inputs = [
        {
            "path": entry["path"],
            "sha256": entry["sha256"],
            "source": entry["source"],
            "split": entry["split"],
        }
        for entry in audit["inputs"]
    ]
    return {
        "schema_version": GALLERY_SCHEMA_VERSION,
        "audit": {
            "schema_version": audit["schema_version"],
            "sha256": hashlib.sha256(audit_bytes).hexdigest(),
        },
        "algorithm": {
            "version": GALLERY_ALGORITHM_VERSION,
            "samples_per_kind_per_group": 1,
            "high_coverage_min": HIGH_COVERAGE_MIN,
            "ranking": "sha256",
            "grouping": ["source", "split", "category_id", "category_name"],
        },
        "inputs": inputs,
        "samples": samples,
        "unavailable": unavailable,
        "summary": {
            "groups": len(audit["groups"]),
            "previews": len(samples),
            "unavailable_buckets": len(unavailable),
        },
    }


def _rank(candidate: _Candidate, sample_kind: str) -> str:
    identity = json.dumps(
        [
            GALLERY_ALGORITHM_VERSION,
            candidate.input_path,
            candidate.annotation_index,
            candidate.annotation_id,
            candidate.image_id,
            sample_kind,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _preview_path(candidate: _Candidate, sample_kind: str, digest: str) -> Path:
    return (
        Path("previews")
        / _slug_with_hash(candidate.source)
        / _slug_with_hash(candidate.split)
        / _slug_with_hash(f"{candidate.category_id}-{candidate.category_name}")
        / f"{sample_kind}--{digest[:24]}.png"
    )


def _slug_with_hash(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "value"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:6]
    return f"{slug[:20]}--{digest}"


def _audit_group_key(group: dict[str, Any]) -> GroupKey:
    return (
        str(group["source"]),
        str(group["split"]),
        group["category_id"],
        str(group["category_name"]),
    )


def _manifest_group_key(sample: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(sample["source"]),
        str(sample["split"]),
        sample["category_id"],
        str(sample["category_name"]),
        str(sample["sample_kind"]),
    )


def _group_sort_key(group_key: GroupKey) -> tuple[str, ...]:
    return group_key[0], group_key[1], str(group_key[2]), group_key[3]


def _format_json(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _markdown_text(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _markdown_link(path: str | None) -> str:
    return f"[preview]({path})" if path else "not available"
