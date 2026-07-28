"""Materialize validated final Stage-B assignments as COCO and YOLO inputs."""

from __future__ import annotations

import copy
import hashlib
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
import yaml

from scripts.check_yolo_dataset import validate_yolo_dataset
from scripts.fetch_hpc_dataset import validate_split_dataset
from src.data.coco_to_yolo import coco_to_yolo_seg, generate_dataset_yaml
from src.data.pothole_mix_final_artifacts import (
    artifact_hashes,
    render_summary,
    write_json,
)
from src.data.pothole_mix_final_types import (
    IMAGE_SUFFIXES,
    MODE,
    SCHEMA_VERSION,
    SPLITS,
    Candidate,
    FrozenFile,
    SceneGroup,
    FINAL_CLASS_ORDER,
)
from src.data.pothole_mix_prepare import _extract_polygons_from_mask


def materialize_dataset(
    *,
    staging: Path,
    destination: Path,
    archive: FrozenFile,
    candidates: list[Candidate],
    assignments: dict[tuple[str, str], str],
    groups: list[SceneGroup],
    split_details: dict[str, Any],
    min_area: float,
    merge_gap_px: int,
    query_capacity: int,
    seed: int,
    config: dict[str, Any],
    evidence_files: dict[str, FrozenFile],
) -> dict[str, Any]:
    """Write and validate the complete versioned dataset inside staging."""

    categories = [
        {"id": index, "name": name, "supercategory": "road_crack"}
        for index, name in enumerate(FINAL_CLASS_ORDER)
    ]
    payloads = {
        split: {
            "info": {
                "description": "Stage-B three-crack proxy-instance dataset",
                "version": "stage_b_three_class_v1",
            },
            "categories": categories,
            "images": [],
            "annotations": [],
        }
        for split in SPLITS
    }
    for split in SPLITS:
        (staging / split / "images").mkdir(parents=True)

    max_instances = 0
    assignments_report: list[dict[str, Any]] = []
    with zipfile.ZipFile(archive.path) as selected:
        members = _validated_archive_members(selected)
        ordered = sorted(
            candidates,
            key=lambda item: (
                SPLITS.index(assignments[item.key]),
                FINAL_CLASS_ORDER.index(item.canonical_class),
                item.canonical_stem,
            ),
        )
        counters = {
            split: {"annotation_id": 1, "image_id": 1}
            for split in SPLITS
        }
        for candidate in ordered:
            split = assignments[candidate.key]
            instance_count = _materialize_candidate(
                staging=staging,
                selected=selected,
                members=members,
                candidate=candidate,
                split=split,
                payload=payloads[split],
                counters=counters[split],
                min_area=min_area,
                merge_gap_px=merge_gap_px,
                query_capacity=query_capacity,
                assignments_report=assignments_report,
            )
            max_instances = max(max_instances, instance_count)

    for split in SPLITS:
        write_json(staging / split / "annotations.json", payloads[split])
        coco_to_yolo_seg(
            staging / split / "annotations.json",
            staging / split / "labels",
        )
    generate_dataset_yaml(
        staging,
        list(FINAL_CLASS_ORDER),
        staging / "dataset.yaml",
    )
    validate_yolo_dataset(staging / "dataset.yaml")
    generate_dataset_yaml(
        destination,
        list(FINAL_CLASS_ORDER),
        staging / "dataset.yaml",
    )
    _write_project_config(staging, destination, config)
    validation = validate_split_dataset(
        staging,
        staging / "project_config.yaml",
    )
    split_counts = _split_counts(payloads)
    summary = {
        "candidate_images": len(candidates),
        "classes": len(FINAL_CLASS_ORDER),
        "dataset_construction_passed": True,
        "max_instances_per_image": max_instances,
        "model_input_validation_ready": True,
        "scene_groups": len(groups),
        "training_dataset_ready": False,
    }
    report = _construction_report(
        destination=destination,
        archive=archive,
        evidence_files=evidence_files,
        split_details=split_details,
        split_counts=split_counts,
        assignments_report=assignments_report,
        min_area=min_area,
        merge_gap_px=merge_gap_px,
        query_capacity=query_capacity,
        validation=validation,
        summary=summary,
    )
    write_json(staging / "construction_report.json", report)
    (staging / "summary.md").write_text(
        render_summary(report),
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "artifact_hashes": artifact_hashes(staging),
        "summary": summary,
    }
    write_json(staging / "dataset_manifest.json", manifest)
    return report


def _materialize_candidate(
    *,
    staging: Path,
    selected: zipfile.ZipFile,
    members: dict[str, zipfile.ZipInfo],
    candidate: Candidate,
    split: str,
    payload: dict[str, Any],
    counters: dict[str, int],
    min_area: float,
    merge_gap_px: int,
    query_capacity: int,
    assignments_report: list[dict[str, Any]],
) -> int:
    image_bytes = _read_member(
        selected,
        members,
        candidate.image_member,
        expected_sha256=candidate.image_sha256,
    )
    mask_bytes = _read_member(
        selected,
        members,
        candidate.mask_member,
        expected_sha256=candidate.mask_sha256,
    )
    image = _decode(image_bytes, label=candidate.image_member)
    mask = _decode(mask_bytes, label=candidate.mask_member)
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"image-mask dimensions differ for {candidate.key}")
    polygons = sorted(
        _extract_polygons_from_mask(
            mask,
            min_area=min_area,
            merge_gap_px=merge_gap_px,
        ),
        key=lambda item: (item["bbox"], item["area"]),
    )
    if not polygons:
        raise ValueError(
            f"candidate produced no proxy instances: {candidate.key}"
        )
    if len(polygons) != candidate.expected_instances:
        raise ValueError(
            "converted instance count differs from frozen policy for "
            f"{candidate.key}: expected {candidate.expected_instances}, "
            f"observed {len(polygons)}"
        )
    if len(polygons) > query_capacity:
        raise ValueError(f"candidate exceeds query capacity: {candidate.key}")
    class_id = FINAL_CLASS_ORDER.index(candidate.canonical_class)
    suffix = PurePosixPath(candidate.image_member).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError(f"candidate image extension is unsupported: {suffix}")
    file_name = f"pm_{class_id}_{candidate.image_sha256[:16]}{suffix}"
    image_path = staging / split / "images" / file_name
    if image_path.exists():
        raise ValueError(f"generated image name collides: {file_name}")
    image_path.write_bytes(image_bytes)
    image_id = counters["image_id"]
    counters["image_id"] += 1
    height, width = image.shape[:2]
    payload["images"].append(
        _image_record(candidate, file_name, image_id, width, height)
    )
    for polygon in polygons:
        annotation_id = counters["annotation_id"]
        counters["annotation_id"] += 1
        payload["annotations"].append(
            _annotation_record(
                candidate,
                polygon,
                annotation_id=annotation_id,
                image_id=image_id,
                class_id=class_id,
            )
        )
    assignments_report.append(
        {
            "canonical_class": candidate.canonical_class,
            "canonical_stem": candidate.canonical_stem,
            "output_file_name": file_name,
            "source_image_sha256": candidate.image_sha256,
            "source_mask_sha256": candidate.mask_sha256,
            "split": split,
        }
    )
    return len(polygons)


def _image_record(
    candidate: Candidate,
    file_name: str,
    image_id: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    return {
        "canonical_class": candidate.canonical_class,
        "canonical_stem": candidate.canonical_stem,
        "file_name": file_name,
        "height": height,
        "id": image_id,
        "original_image_member": candidate.original_image_member,
        "original_mask_member": candidate.original_mask_member,
        "original_split": candidate.original_split,
        "original_subdataset": candidate.original_subdataset,
        "review_flags": list(candidate.review_flags),
        "source_image_sha256": candidate.image_sha256,
        "source_mask_sha256": candidate.mask_sha256,
        "width": width,
    }


def _annotation_record(
    candidate: Candidate,
    polygon: dict[str, Any],
    *,
    annotation_id: int,
    image_id: int,
    class_id: int,
) -> dict[str, Any]:
    return {
        "area": polygon["area"],
        "bbox": polygon["bbox"],
        "category_id": class_id,
        "id": annotation_id,
        "image_id": image_id,
        "iscrowd": 0,
        "proxy_instance_identity": "external_contour_after_7px_dilation",
        "segmentation": [polygon["segmentation"]],
        "source_mask_sha256": candidate.mask_sha256,
    }


def _write_project_config(
    staging: Path,
    destination: Path,
    config: dict[str, Any],
) -> None:
    output_config = copy.deepcopy(config)
    output_config["classes"] = {
        index: class_name
        for index, class_name in enumerate(FINAL_CLASS_ORDER)
    }
    output_config.setdefault("paths", {})["data_splits"] = str(destination)
    (staging / "project_config.yaml").write_text(
        yaml.safe_dump(output_config, sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )


def _split_counts(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "annotation_counts": {
            split: len(payloads[split]["annotations"]) for split in SPLITS
        },
        "class_image_counts": {
            class_name: {
                split: sum(
                    image["canonical_class"] == class_name
                    for image in payloads[split]["images"]
                )
                for split in SPLITS
            }
            for class_name in FINAL_CLASS_ORDER
        },
        "image_counts": {
            split: len(payloads[split]["images"]) for split in SPLITS
        },
    }


def _construction_report(
    *,
    destination: Path,
    archive: FrozenFile,
    evidence_files: dict[str, FrozenFile],
    split_details: dict[str, Any],
    split_counts: dict[str, Any],
    assignments_report: list[dict[str, Any]],
    min_area: float,
    merge_gap_px: int,
    query_capacity: int,
    validation: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "dataset": {
            "name": "stage_b_three_class_v1",
            "output_dir": str(destination),
            "proxy_instance_identity": (
                "external_contour_after_7px_dilation"
            ),
        },
        "taxonomy": _taxonomy(),
        "conversion": {
            "merge_gap_px": merge_gap_px,
            "min_area": min_area,
            "query_capacity": query_capacity,
        },
        "evidence": {
            "selected_archive": {
                "bytes": archive.path.stat().st_size,
                "path": str(archive.path),
                "sha256": archive.sha256,
            },
            **{
                name: {"path": str(item.path), "sha256": item.sha256}
                for name, item in evidence_files.items()
            },
        },
        "split_policy": {
            **split_details,
            "original_splits_reused": False,
            "scene_groups_locked": True,
        },
        "splits": split_counts,
        "assignments": sorted(
            assignments_report,
            key=lambda item: (
                item["canonical_class"],
                item["canonical_stem"],
            ),
        ),
        "validation": {
            "coco_split_validator": validation,
            "yolo_validator_passed": True,
        },
        "summary": summary,
        "remaining_gates": [
            "review final ground-truth conversion overlays",
            "pass controlled overfit for all three model pipelines",
        ],
    }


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
                f"selected archive contains an unsafe path: {member.filename}"
            )
        if member.flag_bits & 0x1:
            raise ValueError(
                f"selected archive contains an encrypted file: {member.filename}"
            )
        if stat.S_ISLNK(mode):
            raise ValueError(
                f"selected archive contains a symbolic link: {member.filename}"
            )
        if normalized in members or normalized.casefold() in folded:
            raise ValueError(
                f"selected archive contains a duplicate path: {member.filename}"
            )
        members[normalized] = member
        folded.add(normalized.casefold())
    return members


def _read_member(
    archive: zipfile.ZipFile,
    members: dict[str, zipfile.ZipInfo],
    member_name: str,
    *,
    expected_sha256: str,
) -> bytes:
    member = members.get(member_name)
    if member is None or member.is_dir():
        raise ValueError(f"selected archive member is missing: {member_name}")
    payload = archive.read(member)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"selected archive member SHA-256 differs: {member_name}")
    return payload


def _decode(payload: bytes, *, label: str) -> np.ndarray:
    decoded = cv2.imdecode(
        np.frombuffer(payload, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if decoded is None:
        raise ValueError(f"selected archive member is not decodable: {label}")
    return decoded


def _unsafe_member(value: str) -> bool:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    return (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(part.endswith(":") for part in path.parts)
    )


def _taxonomy() -> dict[str, Any]:
    return {
        "class_ids": {
            class_name: index
            for index, class_name in enumerate(FINAL_CLASS_ORDER)
        },
        "class_order": list(FINAL_CLASS_ORDER),
    }
