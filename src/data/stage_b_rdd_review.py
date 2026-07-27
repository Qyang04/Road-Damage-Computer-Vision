"""Read-only gallery selection for nonrectangular RDD Stage-B candidates."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.stage_b_quarantine import (
    INVALID_GEOMETRY_CODES,
    RDD_SOURCE,
    RECTANGLE_CODES,
)
from src.data.stage_b_rdd_review_artifacts import publish_rdd_review_gallery

SCHEMA_VERSION = "1.0"
NONRECT_REASON = "rdd_non_rectangular_pending_human_review"
SPLIT_ORDER = ("train", "val", "test")
SAMPLE_KINDS = (
    "high_instance_image",
    "four_vertex_nonrectangular",
    "low_coverage",
    "multipart_segmentation",
    "unflagged_nonrectangular",
    "other_nonrectangular",
)


@dataclass(frozen=True)
class RddReviewCandidate:
    split: str
    annotation_id: Any
    image_id: Any
    file_name: str
    image_width: int
    image_height: int
    category_id: Any
    category_name: str
    annotation: dict[str, Any]
    geometry_flags: tuple[str, ...]
    image_flags: tuple[str, ...]
    evidence_flags: tuple[str, ...]
    provenance: dict[str, Any]


def generate_stage_b_rdd_review_gallery(
    *,
    splits_dir: str | Path,
    quarantine_manifest_path: str | Path,
    provenance_report_path: str | Path,
    output_dir: str | Path,
    samples_per_class: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Publish sampled RDD evidence without accepting or rewriting annotations."""

    root = Path(splits_dir).resolve()
    destination = Path(output_dir).resolve()
    _validate_options(
        root,
        destination,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    quarantine_path = Path(quarantine_manifest_path).resolve()
    provenance_path = Path(provenance_report_path).resolve()
    quarantine = _load_report(
        quarantine_path,
        expected_mode="read_only_quarantine_dry_run",
        label="R3 quarantine manifest",
    )
    provenance = _load_report(
        provenance_path,
        expected_mode="read_only_provenance_reconstruction",
        label="R2 provenance report",
    )
    _validate_read_only_contract(quarantine)
    _validate_embedded_provenance_hash(quarantine, provenance_path)

    quarantine_inputs = _normalize_inputs(
        quarantine,
        label="R3 quarantine manifest",
    )
    provenance_inputs = _normalize_inputs(
        provenance,
        label="R2 provenance report",
    )
    if quarantine_inputs != provenance_inputs:
        raise ValueError("R2 and R3 split evidence differs")
    current, current_inputs = _load_current_dataset(
        root,
        tuple(item["split"] for item in quarantine_inputs),
    )
    _validate_current_inputs(current_inputs, quarantine_inputs)

    decisions = _index_decisions(quarantine, current)
    provenance_records = _index_provenance(provenance, current, decisions)
    candidates = _collect_candidates(current, decisions, provenance_records)
    selected = _select_candidates(
        candidates,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    eligible_by_class = dict(
        sorted(Counter(item.category_name for item in candidates).items())
    )
    eligible_by_split_and_class = [
        {
            "split": split,
            "category_name": category,
            "annotations": count,
        }
        for (split, category), count in sorted(
            Counter(
                (item.split, item.category_name) for item in candidates
            ).items(),
            key=lambda item: (
                _split_rank(item[0][0]),
                item[0][1],
            ),
        )
    ]
    return publish_rdd_review_gallery(
        splits_dir=root,
        output_dir=destination,
        quarantine_evidence=_evidence_file(quarantine_path),
        provenance_evidence=_evidence_file(provenance_path),
        inputs=current_inputs,
        candidates=candidates,
        selected=selected,
        eligible_by_class=eligible_by_class,
        eligible_by_split_and_class=eligible_by_split_and_class,
        samples_per_class=samples_per_class,
        seed=seed,
    )


def _validate_options(
    root: Path,
    destination: Path,
    *,
    samples_per_class: int,
    seed: int,
) -> None:
    if not root.is_dir():
        raise FileNotFoundError(f"Split dataset directory does not exist: {root}")
    if destination == root or destination.is_relative_to(root):
        raise ValueError(
            f"RDD review output directory must not be inside the dataset: {destination}"
        )
    if destination.exists():
        raise FileExistsError(
            f"RDD review output directory already exists: {destination}"
        )
    if (
        isinstance(samples_per_class, bool)
        or not isinstance(samples_per_class, int)
        or samples_per_class < 1
    ):
        raise ValueError("samples_per_class must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")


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
    if report.get("schema_version") != "1.0":
        raise ValueError(f"{label} schema_version must be '1.0'")
    if report.get("mode") != expected_mode:
        raise ValueError(f"{label} mode must be {expected_mode!r}")
    return report


def _validate_read_only_contract(report: dict[str, Any]) -> None:
    expected = {
        "annotations_deleted": 0,
        "annotations_rewritten": 0,
        "dataset_outputs_written": 0,
        "images_deleted": 0,
        "images_moved": 0,
    }
    if report.get("read_only") != expected:
        raise ValueError("R3 manifest does not carry the expected read-only contract")
    summary = report.get("summary")
    if (
        not isinstance(summary, dict)
        or summary.get("training_dataset_ready") is not False
    ):
        raise ValueError("R3 manifest must explicitly mark the dataset not training-ready")


def _validate_embedded_provenance_hash(
    quarantine: dict[str, Any],
    provenance_path: Path,
) -> None:
    upstream = quarantine.get("upstream_evidence")
    evidence = upstream.get("r2_provenance") if isinstance(upstream, dict) else None
    expected = evidence.get("sha256") if isinstance(evidence, dict) else None
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or _sha256_file(provenance_path) != expected.lower()
    ):
        raise ValueError(
            "R2 provenance report does not match the R3 evidence SHA-256"
        )


def _normalize_inputs(
    report: dict[str, Any],
    *,
    label: str,
) -> tuple[dict[str, Any], ...]:
    raw_inputs = report.get("inputs")
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ValueError(f"{label} inputs must be a non-empty list")
    normalized = []
    seen: set[str] = set()
    for raw in raw_inputs:
        if not isinstance(raw, dict):
            raise ValueError(f"{label} input records must be objects")
        split = raw.get("split")
        path = raw.get("path")
        sha256 = raw.get("sha256")
        images = raw.get("images", raw.get("image_count"))
        annotations = raw.get("annotations", raw.get("annotation_count"))
        if not isinstance(split, str) or not split or split in seen:
            raise ValueError(f"{label} split inputs must be unique names")
        seen.add(split)
        if (
            not isinstance(path, str)
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or not isinstance(images, int)
            or images < 0
            or not isinstance(annotations, int)
            or annotations < 0
        ):
            raise ValueError(f"{label} has an invalid input for split {split!r}")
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


def _load_current_dataset(
    root: Path,
    split_names: tuple[str, ...],
) -> tuple[dict[tuple[str, Any], dict[str, Any]], list[dict[str, Any]]]:
    records: dict[tuple[str, Any], dict[str, Any]] = {}
    inputs = []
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
        images = _index_coco(coco.get("images"), label=f"{split} images")
        annotations = _index_coco(
            coco.get("annotations"),
            label=f"{split} annotations",
        )
        categories = _index_coco(
            coco.get("categories"),
            label=f"{split} categories",
        )
        for annotation_id, annotation in annotations.items():
            image_id = annotation.get("image_id")
            category_id = annotation.get("category_id")
            image = images.get(image_id)
            category = categories.get(category_id)
            if image is None or category is None:
                raise ValueError(
                    f"Current annotation {(split, annotation_id)!r} has an "
                    "unknown image or category"
                )
            records[(split, annotation_id)] = {
                "split": split,
                "annotation_id": annotation_id,
                "image_id": image_id,
                "file_name": str(image.get("file_name", "")),
                "image_width": image.get("width"),
                "image_height": image.get("height"),
                "category_id": category_id,
                "category_name": str(category.get("name", "")),
                "annotation": annotation,
            }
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


def _index_coco(raw: Any, *, label: str) -> dict[Any, dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a list")
    indexed = {}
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
        raise ValueError("Current split count differs from R2/R3 evidence")
    for observed, expected in zip(current, evidence, strict=True):
        if observed["split"] != expected["split"] or observed["path"] != expected["path"]:
            raise ValueError("Current split identity differs from R2/R3 evidence")
        if observed["sha256"] != expected["sha256"]:
            raise ValueError(
                f"{observed['split']} current split SHA-256 differs from R2/R3 evidence"
            )
        if (
            observed["images"] != expected["images"]
            or observed["annotations"] != expected["annotations"]
        ):
            raise ValueError("Current split counts differ from R2/R3 evidence")


def _index_decisions(
    quarantine: dict[str, Any],
    current: dict[tuple[str, Any], dict[str, Any]],
) -> dict[tuple[str, Any], dict[str, Any]]:
    raw = quarantine.get("decisions")
    if not isinstance(raw, list):
        raise ValueError("R3 decisions must be a list")
    indexed = {}
    for decision in raw:
        if not isinstance(decision, dict):
            raise ValueError("R3 decisions must contain objects")
        key = (decision.get("split"), decision.get("annotation_id"))
        if key in indexed:
            raise ValueError(f"R3 decisions contain duplicate key {key!r}")
        indexed[key] = decision
    if indexed.keys() != current.keys():
        raise ValueError("R3 decision keys do not match current COCO annotations")
    for key, decision in indexed.items():
        _validate_identity(decision, current[key], label="R3 decision")
    summary = quarantine["summary"]
    counts = Counter(item.get("disposition") for item in indexed.values())
    if (
        summary.get("annotations_total") != len(indexed)
        or any(summary.get(name) != counts[name] for name in ("retained", "quarantined", "rejected"))
    ):
        raise ValueError("R3 summary counts do not match its annotation decisions")
    return indexed


def _index_provenance(
    provenance: dict[str, Any],
    current: dict[tuple[str, Any], dict[str, Any]],
    decisions: dict[tuple[str, Any], dict[str, Any]],
) -> dict[tuple[str, Any], dict[str, Any]]:
    raw = provenance.get("annotations")
    if not isinstance(raw, list):
        raise ValueError("R2 annotations must be a list")
    indexed = {}
    for record in raw:
        if not isinstance(record, dict):
            raise ValueError("R2 annotations must contain objects")
        key = (record.get("split"), record.get("annotation_id"))
        if key in indexed:
            raise ValueError(f"R2 annotations contain duplicate key {key!r}")
        indexed[key] = record
    if indexed.keys() != current.keys():
        raise ValueError("R2 annotation keys do not match current COCO annotations")
    for key, record in indexed.items():
        _validate_identity(record, current[key], label="R2 annotation")
        source = record.get("source")
        source_dataset = source.get("dataset") if isinstance(source, dict) else None
        if source_dataset != decisions[key].get("source_dataset"):
            raise ValueError(f"R2/R3 source identity differs for annotation {key!r}")
    return indexed


def _validate_identity(
    evidence: dict[str, Any],
    current: dict[str, Any],
    *,
    label: str,
) -> None:
    for field in (
        "image_id",
        "file_name",
        "category_id",
        "category_name",
    ):
        if field in evidence and evidence.get(field) != current[field]:
            raise ValueError(f"{label} identity differs for field {field!r}")


def _collect_candidates(
    current: dict[tuple[str, Any], dict[str, Any]],
    decisions: dict[tuple[str, Any], dict[str, Any]],
    provenance: dict[tuple[str, Any], dict[str, Any]],
) -> list[RddReviewCandidate]:
    candidates = []
    for key, decision in decisions.items():
        if (
            decision.get("source_dataset") != RDD_SOURCE
            or decision.get("disposition") != "quarantined"
            or decision.get("reasons") != [NONRECT_REASON]
        ):
            continue
        geometry_flags = _string_tuple(
            decision.get("geometry_flags"),
            label=f"R3 geometry flags for {key!r}",
        )
        image_flags = _string_tuple(
            decision.get("image_flags"),
            label=f"R3 image flags for {key!r}",
        )
        evidence_flags = _string_tuple(
            decision.get("evidence_flags"),
            label=f"R3 evidence flags for {key!r}",
        )
        if set(geometry_flags).intersection(RECTANGLE_CODES):
            raise ValueError(f"R3 nonrectangular candidate has rectangle flags: {key!r}")
        if set(geometry_flags).intersection(INVALID_GEOMETRY_CODES):
            raise ValueError(f"R3 nonrectangular candidate has invalid geometry: {key!r}")
        source_record = provenance[key].get("source")
        if (
            provenance[key].get("status") != "resolved"
            or not isinstance(source_record, dict)
            or source_record.get("dataset") != RDD_SOURCE
        ):
            raise ValueError(f"RDD review candidate lacks resolved R2 provenance: {key!r}")
        item = current[key]
        if (
            isinstance(item["image_width"], bool)
            or not isinstance(item["image_width"], int)
            or item["image_width"] < 1
            or isinstance(item["image_height"], bool)
            or not isinstance(item["image_height"], int)
            or item["image_height"] < 1
        ):
            raise ValueError(f"RDD review candidate has invalid image dimensions: {key!r}")
        candidates.append(
            RddReviewCandidate(
                **item,
                geometry_flags=geometry_flags,
                image_flags=image_flags,
                evidence_flags=evidence_flags,
                provenance=dict(source_record),
            )
        )
    if not candidates:
        raise ValueError("R3 manifest contains no RDD nonrectangular review candidates")
    return candidates


def _string_tuple(raw: Any, *, label: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError(f"{label} must be a list of strings")
    return tuple(raw)


def _select_candidates(
    candidates: list[RddReviewCandidate],
    *,
    samples_per_class: int,
    seed: int,
) -> list[tuple[RddReviewCandidate, str]]:
    grouped: dict[tuple[Any, str], list[RddReviewCandidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[(candidate.category_id, candidate.category_name)].append(candidate)
    selected = []
    for key in sorted(grouped, key=lambda item: (str(item[1]), str(item[0]))):
        selected.extend(
            _select_class_candidates(
                grouped[key],
                limit=samples_per_class,
                seed=seed,
            )
        )
    return selected


def _select_class_candidates(
    candidates: list[RddReviewCandidate],
    *,
    limit: int,
    seed: int,
) -> list[tuple[RddReviewCandidate, str]]:
    ranked = sorted(candidates, key=lambda item: _selection_rank(item, seed=seed))
    selected: list[tuple[RddReviewCandidate, str]] = []
    used: set[tuple[str, str]] = set()
    for split in sorted({item.split for item in ranked}, key=_split_rank):
        candidate = next(
            (
                item
                for item in ranked
                if item.split == split and _candidate_key(item) not in used
            ),
            None,
        )
        if candidate is not None:
            selected.append((candidate, _sample_kind(candidate)))
            used.add(_candidate_key(candidate))
        if len(selected) == limit:
            return selected

    buckets = {
        kind: [
            item
            for item in ranked
            if _sample_kind(item) == kind and _candidate_key(item) not in used
        ]
        for kind in SAMPLE_KINDS
    }
    offsets = {kind: 0 for kind in SAMPLE_KINDS}
    while len(selected) < limit:
        progressed = False
        for kind in SAMPLE_KINDS:
            bucket = buckets[kind]
            while offsets[kind] < len(bucket):
                candidate = bucket[offsets[kind]]
                offsets[kind] += 1
                key = _candidate_key(candidate)
                if key in used:
                    continue
                selected.append((candidate, kind))
                used.add(key)
                progressed = True
                break
            if len(selected) == limit:
                return selected
        if not progressed:
            break
    return selected


def _sample_kind(candidate: RddReviewCandidate) -> str:
    geometry = set(candidate.geometry_flags)
    evidence = set(candidate.evidence_flags)
    if "image_over_query_capacity" in evidence:
        return "high_instance_image"
    if "four_vertex_polygon" in geometry:
        return "four_vertex_nonrectangular"
    if "low_bbox_coverage" in geometry:
        return "low_coverage"
    if "multipart_segmentation" in geometry:
        return "multipart_segmentation"
    if not geometry:
        return "unflagged_nonrectangular"
    return "other_nonrectangular"


def _selection_rank(
    candidate: RddReviewCandidate,
    *,
    seed: int,
) -> tuple[int, str]:
    digest = hashlib.sha256(
        (
            f"{seed}|{candidate.split}|{candidate.category_id}|"
            f"{candidate.image_id}|{candidate.annotation_id}"
        ).encode("utf-8")
    ).hexdigest()
    return SAMPLE_KINDS.index(_sample_kind(candidate)), digest


def _candidate_key(candidate: RddReviewCandidate) -> tuple[str, str]:
    return candidate.split, str(candidate.annotation_id)


def _split_rank(split: str) -> tuple[int, str]:
    try:
        return SPLIT_ORDER.index(split), split
    except ValueError:
        return len(SPLIT_ORDER), split


def _evidence_file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha256_file(path)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
