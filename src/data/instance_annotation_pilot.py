"""Prepare a frozen 20-image pilot for human true-instance annotation."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.data.instance_annotation_common import (
    artifact_hashes,
    decode_coco_segmentation,
    load_json_object,
    publish_new_directory,
    read_image,
    render_mask_comparison,
    sha256_file,
    write_json,
    write_png,
)
from src.data.pothole_mix_final_types import FINAL_CLASS_ORDER


PILOT_SCHEMA_VERSION = "1.0"
PILOT_MODE = "prepare_three_class_true_instance_annotation_pilot"
EXPECTED_CLASS_IMAGE_COUNTS = {
    "Alligator Crack": 7,
    "Longitudinal Crack": 7,
    "Transverse Crack": 6,
}


def prepare_true_instance_annotation_pilot(
    *,
    dataset_root: str | Path,
    subset_annotations_path: str | Path,
    subset_manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Publish a read-only human-annotation package from verified subset evidence."""

    dataset = Path(dataset_root).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"source dataset does not exist: {dataset}")
    if destination.is_relative_to(dataset):
        raise ValueError("pilot output must be outside the source dataset")

    dataset_manifest_path = dataset / "dataset_manifest.json"
    train_annotations_path = dataset / "train" / "annotations.json"
    images_dir = dataset / "train" / "images"
    dataset_manifest = load_json_object(
        dataset_manifest_path,
        label="dataset manifest",
    )
    source_coco = load_json_object(
        train_annotations_path,
        label="source train annotations",
    )
    subset_path = Path(subset_annotations_path).expanduser().resolve()
    subset_manifest_file = Path(subset_manifest_path).expanduser().resolve()
    subset_coco = load_json_object(
        subset_path,
        label="balanced subset annotations",
    )
    subset_manifest = load_json_object(
        subset_manifest_file,
        label="balanced subset manifest",
    )
    context = _validate_inputs(
        dataset=dataset,
        dataset_manifest=dataset_manifest,
        train_annotations_path=train_annotations_path,
        source_coco=source_coco,
        subset_path=subset_path,
        subset_coco=subset_coco,
        subset_manifest_file=subset_manifest_file,
        subset_manifest=subset_manifest,
        images_dir=images_dir,
    )
    frozen_hashes = {
        path: sha256_file(path)
        for path in (
            dataset_manifest_path,
            train_annotations_path,
            subset_path,
            subset_manifest_file,
            *context["image_paths"],
        )
    }

    def build_staging(staging: Path) -> dict[str, Any]:
        manifest = _materialize_pilot(
            staging=staging,
            source_coco=source_coco,
            subset_coco=subset_coco,
            subset_manifest=subset_manifest,
            dataset_manifest_path=dataset_manifest_path,
            train_annotations_path=train_annotations_path,
            subset_path=subset_path,
            subset_manifest_file=subset_manifest_file,
            images_dir=images_dir,
            context=context,
        )
        for path, digest in frozen_hashes.items():
            if sha256_file(path) != digest:
                raise ValueError(f"source changed during pilot publication: {path}")
        return manifest

    return publish_new_directory(
        destination,
        build_staging=build_staging,
    )


def _validate_inputs(
    *,
    dataset: Path,
    dataset_manifest: dict[str, Any],
    train_annotations_path: Path,
    source_coco: dict[str, Any],
    subset_path: Path,
    subset_coco: dict[str, Any],
    subset_manifest_file: Path,
    subset_manifest: dict[str, Any],
    images_dir: Path,
) -> dict[str, Any]:
    summary = dataset_manifest.get("summary")
    stored_hashes = dataset_manifest.get("artifact_hashes")
    if (
        dataset_manifest.get("mode")
        != "construct_pothole_mix_three_crack_stage_b"
        or not isinstance(summary, dict)
        or summary.get("dataset_construction_passed") is not True
        or not isinstance(stored_hashes, dict)
    ):
        raise ValueError("source dataset manifest is not construction evidence")
    source_sha256 = sha256_file(train_annotations_path)
    if stored_hashes.get("train/annotations.json") != source_sha256:
        raise ValueError("source train annotation SHA-256 differs from its manifest")
    if (
        subset_manifest.get("schema_version") != "1.1"
        or subset_manifest.get("status") != "pass"
        or subset_manifest.get("engineering_only") is not True
        or subset_manifest.get("selection_policy")
        != "class_balanced_low_density"
        or subset_manifest.get("subset_size") != 20
        or subset_manifest.get("selected_positive_images") != 20
        or subset_manifest.get("selected_negative_images") != 0
        or subset_manifest.get("class_balance_passed") is not True
        or subset_manifest.get("source_annotation_sha256") != source_sha256
        or subset_manifest.get("subset_annotation_sha256")
        != sha256_file(subset_path)
        or subset_manifest.get("class_image_targets")
        != EXPECTED_CLASS_IMAGE_COUNTS
        or subset_manifest.get("category_images")
        != EXPECTED_CLASS_IMAGE_COUNTS
    ):
        raise ValueError("balanced subset manifest does not pass the pilot contract")
    source_categories = _categories_by_id(source_coco)
    subset_categories = _categories_by_id(subset_coco)
    if source_categories != subset_categories:
        raise ValueError("source and subset categories differ")
    images = _records_by_id(subset_coco, "images", "image")
    annotations = _records_by_id(subset_coco, "annotations", "annotation")
    if len(images) != 20:
        raise ValueError("balanced subset must contain exactly 20 images")
    selected_ids = subset_manifest.get("selected_image_ids")
    if (
        not isinstance(selected_ids, list)
        or set(selected_ids) != set(images)
        or len(selected_ids) != len(set(selected_ids))
    ):
        raise ValueError("balanced subset image IDs differ from its manifest")
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations.values():
        image_id = _integer(annotation.get("image_id"), "annotation image_id")
        category_id = _integer(
            annotation.get("category_id"),
            "annotation category_id",
        )
        if image_id not in images or category_id not in subset_categories:
            raise ValueError("subset annotation references an unknown record")
        if bool(annotation.get("iscrowd", 0)):
            raise ValueError("pilot subset cannot contain crowd annotations")
        annotations_by_image[image_id].append(annotation)
    image_classes: dict[int, str] = {}
    for image_id, image in images.items():
        class_names = {
            subset_categories[
                _integer(annotation["category_id"], "annotation category_id")
            ]
            for annotation in annotations_by_image[image_id]
        }
        canonical_class = image.get("canonical_class")
        if (
            len(class_names) != 1
            or canonical_class not in FINAL_CLASS_ORDER
            or class_names != {canonical_class}
        ):
            raise ValueError(
                f"pilot image {image_id} does not have one expected source class"
            )
        image_classes[image_id] = str(canonical_class)
    observed_class_images = Counter(image_classes.values())
    if dict(observed_class_images) != EXPECTED_CLASS_IMAGE_COUNTS:
        raise ValueError("subset class-image balance differs from the pilot contract")
    category_instances = Counter(
        subset_categories[
            _integer(annotation["category_id"], "annotation category_id")
        ]
        for annotation in annotations.values()
    )
    if dict(category_instances) != subset_manifest.get("category_instances"):
        raise ValueError("subset class-instance counts differ from its manifest")
    maximum_instances = max(map(len, annotations_by_image.values()))
    if maximum_instances != subset_manifest.get("max_instances_per_image"):
        raise ValueError("subset maximum instance count differs from its manifest")
    image_paths = []
    for image in images.values():
        file_name = _safe_file_name(image.get("file_name"))
        image_path = images_dir / file_name
        if not image_path.is_file():
            raise FileNotFoundError(f"pilot image does not exist: {image_path}")
        expected = image.get("source_image_sha256")
        observed = sha256_file(image_path)
        if expected != observed:
            raise ValueError(f"image SHA-256 differs for {file_name}")
        relative = f"train/images/{file_name}"
        if stored_hashes.get(relative) != observed:
            raise ValueError(f"dataset manifest image SHA-256 differs for {file_name}")
        image_paths.append(image_path)
    return {
        "annotations_by_image": annotations_by_image,
        "category_instances": category_instances,
        "image_classes": image_classes,
        "image_paths": image_paths,
        "images": images,
        "maximum_instances": maximum_instances,
        "source_categories": source_categories,
        "stored_hashes": stored_hashes,
        "dataset": dataset,
        "subset_manifest_file": subset_manifest_file,
    }


def _materialize_pilot(
    *,
    staging: Path,
    source_coco: dict[str, Any],
    subset_coco: dict[str, Any],
    subset_manifest: dict[str, Any],
    dataset_manifest_path: Path,
    train_annotations_path: Path,
    subset_path: Path,
    subset_manifest_file: Path,
    images_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    for directory in (
        "annotations",
        "images",
        "reference_masks",
        "reference_overlays",
    ):
        (staging / directory).mkdir(parents=True)
    blank_images: list[dict[str, Any]] = []
    image_records: list[dict[str, Any]] = []
    annotations_by_image = context["annotations_by_image"]
    source_categories = context["source_categories"]
    for image_id in sorted(context["images"]):
        image_record = context["images"][image_id]
        file_name = _safe_file_name(image_record.get("file_name"))
        source_image_path = images_dir / file_name
        destination_image = staging / "images" / file_name
        destination_image.write_bytes(source_image_path.read_bytes())
        image = read_image(source_image_path)
        height, width = image.shape[:2]
        if (
            image_record.get("height") != height
            or image_record.get("width") != width
        ):
            raise ValueError(f"image dimensions differ from COCO for {file_name}")
        masks = [
            decode_coco_segmentation(
                annotation.get("segmentation"),
                height=height,
                width=width,
            )
            for annotation in annotations_by_image[image_id]
        ]
        union_mask = np.any(np.stack(masks), axis=0)
        reference_name = f"{Path(file_name).stem}.png"
        mask_sha256 = write_png(
            staging / "reference_masks" / reference_name,
            union_mask.astype(np.uint8) * 255,
        )
        expected_class = context["image_classes"][image_id]
        overlay = render_mask_comparison(
            image,
            [union_mask],
            [
                f"REFERENCE ONLY: {expected_class}; "
                f"proxy components={len(masks)}"
            ],
            heading="Do not submit this proxy mask as human instance truth",
        )
        overlay_sha256 = write_png(
            staging / "reference_overlays" / reference_name,
            overlay,
        )
        blank_images.append(
            {
                "file_name": file_name,
                "height": height,
                "id": image_id,
                "width": width,
            }
        )
        image_records.append(
            {
                "expected_class": expected_class,
                "file_name": file_name,
                "height": height,
                "pilot_image_id": image_id,
                "proxy_annotation_ids": sorted(
                    _integer(annotation["id"], "annotation id")
                    for annotation in annotations_by_image[image_id]
                ),
                "proxy_instances": len(masks),
                "reference_mask": f"reference_masks/{reference_name}",
                "reference_mask_sha256": mask_sha256,
                "reference_overlay": f"reference_overlays/{reference_name}",
                "reference_overlay_sha256": overlay_sha256,
                "source_image_sha256": sha256_file(source_image_path),
                "source_provenance": {
                    key: image_record[key]
                    for key in (
                        "canonical_class",
                        "canonical_stem",
                        "original_image_member",
                        "original_mask_member",
                        "original_split",
                        "original_subdataset",
                        "source_mask_sha256",
                    )
                    if key in image_record
                },
                "width": width,
            }
        )
    categories = [
        {
            "id": category_id,
            "name": class_name,
            "supercategory": "road_crack",
        }
        for category_id, class_name in sorted(source_categories.items())
    ]
    write_json(
        staging / "annotations" / "instances_pilot_blank.json",
        {
            "info": {
                "description": "Stage-B true-instance human annotation pilot",
                "version": "stage_b_true_instance_pilot_v1",
            },
            "licenses": source_coco.get("licenses", []),
            "categories": categories,
            "images": blank_images,
            "annotations": [],
        },
    )
    (staging / "annotation_protocol.md").write_text(
        _annotation_protocol(),
        encoding="utf-8",
        newline="\n",
    )
    _write_review_decisions(staging / "review_decisions.csv", image_records)
    summary = {
        "class_images": dict(EXPECTED_CLASS_IMAGE_COUNTS),
        "human_annotation_status": "pending",
        "images": len(image_records),
        "maximum_proxy_instances_per_image": context["maximum_instances"],
        "proxy_instances": sum(context["category_instances"].values()),
        "training_dataset_ready": False,
    }
    manifest: dict[str, Any] = {
        "schema_version": PILOT_SCHEMA_VERSION,
        "mode": PILOT_MODE,
        "evidence": {
            "dataset_manifest": _evidence(dataset_manifest_path),
            "source_train_annotations": _evidence(train_annotations_path),
            "subset_annotations": _evidence(subset_path),
            "subset_manifest": _evidence(subset_manifest_file),
        },
        "taxonomy": {
            "class_order": list(FINAL_CLASS_ORDER),
            "category_ids_by_class": {
                class_name: category_id
                for category_id, class_name in source_categories.items()
            },
        },
        "selection": {
            "class_image_targets": subset_manifest["class_image_targets"],
            "policy": subset_manifest["selection_policy"],
            "seed": subset_manifest.get("seed"),
            "subset_size": subset_manifest["subset_size"],
        },
        "images": image_records,
        "summary": summary,
        "read_only": {
            "human_annotations_created": 0,
            "source_annotations_changed": 0,
            "source_images_changed": 0,
        },
    }
    (staging / "summary.md").write_text(
        _render_summary(manifest),
        encoding="utf-8",
        newline="\n",
    )
    manifest["artifact_hashes"] = artifact_hashes(
        staging,
        excluded_names={"manifest.json"},
    )
    write_json(staging / "manifest.json", manifest)
    return manifest


def _categories_by_id(coco: dict[str, Any]) -> dict[int, str]:
    raw = coco.get("categories")
    if not isinstance(raw, list) or not raw:
        raise ValueError("COCO categories must be a non-empty list")
    categories: dict[int, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("COCO categories must be objects")
        category_id = _integer(item.get("id"), "category id")
        name = item.get("name")
        if (
            not isinstance(name, str)
            or name not in FINAL_CLASS_ORDER
            or category_id in categories
        ):
            raise ValueError("COCO category identity is invalid")
        categories[category_id] = name
    if set(categories.values()) != set(FINAL_CLASS_ORDER):
        raise ValueError("COCO categories do not match the pilot taxonomy")
    return categories


def _records_by_id(
    coco: dict[str, Any],
    key: str,
    label: str,
) -> dict[int, dict[str, Any]]:
    raw = coco.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"COCO {key} must be a non-empty list")
    records: dict[int, dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"COCO {key} must contain objects")
        identifier = _integer(item.get("id"), f"{label} id")
        if identifier in records:
            raise ValueError(f"COCO contains duplicate {label} IDs")
        records[identifier] = item
    return records


def _safe_file_name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or Path(value).name != value
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"unsafe image file name: {value}")
    return value


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _evidence(path: Path) -> dict[str, Any]:
    return {
        "bytes": path.stat().st_size,
        "path": str(path),
        "sha256": sha256_file(path),
    }


def _write_review_decisions(
    path: Path,
    image_records: list[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ("file_name", "expected_class", "decision", "annotator", "notes")
        )
        for item in image_records:
            writer.writerow(
                (item["file_name"], item["expected_class"], "pending", "", "")
            )


def _annotation_protocol() -> str:
    return """# Stage-B True-Instance Annotation Pilot

## Scope

Annotate every visible instance belonging to Alligator Crack, Longitudinal
Crack, or Transverse Crack in all 20 images.

## Instance rule

- One physically coherent crack or crack network is one instance.
- Do not split an instance only because thin pixels are disconnected by image
  noise, compression, glare, paint, shadow, or a short occlusion.
- Do not merge spatially separate damage regions merely because they share a
  class.
- Trace the visible damage boundary with polygons; bounding-box masks are not
  accepted.
- The expected class in `review_decisions.csv` describes the source selection.
  It is not permission to ignore another configured class visible in the image.
- Use the reference masks and overlays only to locate candidate damage. They
  are proxy connected components and must not be submitted as human truth.

## Review decision

Set each row in `review_decisions.csv` to `accept` only after the image is
completely annotated. Set it to `quarantine` when instance identity remains
ambiguous and explain why in `notes`. A quarantined image must be replaced
before the controlled-overfit pilot can proceed.

## Export

Export COCO Instance Segmentation with polygons, all 20 images, and exactly the
three configured class names. Do not resize or rename the images.
"""


def _render_summary(manifest: dict[str, Any]) -> str:
    summary = manifest["summary"]
    lines = [
        "# Stage-B True-Instance Annotation Pilot",
        "",
        "The current dataset and proxy annotations were not changed.",
        "",
        "## Status",
        "",
        f"- Pilot images: {summary['images']}",
        "- Human annotation status: PENDING",
        "- Training dataset ready: NO",
        "",
        "## Balanced Image Counts",
        "",
        "| Class | Images |",
        "|---|---:|",
    ]
    for class_name, count in summary["class_images"].items():
        lines.append(f"| {class_name} | {count} |")
    lines.extend(
        (
            "",
            "## Package",
            "",
            "- `images/`: exact images to upload",
            "- `annotations/instances_pilot_blank.json`: blank COCO template",
            "- `reference_masks/`: proxy semantic references only",
            "- `reference_overlays/`: proxy reference overlays only",
            "- `annotation_protocol.md`: mandatory instance rule",
            "- `review_decisions.csv`: per-image human decision",
            "- `manifest.json`: hashes and provenance",
            "",
        )
    )
    return "\n".join(lines)
