"""Validate returned human COCO instance annotations for the 20-image pilot."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.data.instance_annotation_common import (
    artifact_hashes,
    decode_coco_segmentation,
    is_rectangle_like_mask,
    load_json_object,
    publish_new_directory,
    read_image,
    render_mask_comparison,
    sha256_file,
    write_json,
    write_png,
)
from src.data.instance_annotation_pilot import (
    PILOT_MODE,
    PILOT_SCHEMA_VERSION,
)
from src.data.pothole_mix_final_types import FINAL_CLASS_ORDER


VALIDATION_SCHEMA_VERSION = "1.0"
VALIDATION_MODE = "validate_three_class_true_instance_annotation_pilot"
MAX_INSTANCES_PER_IMAGE = 100


def validate_true_instance_annotation_pilot(
    *,
    pilot_dir: str | Path,
    annotations_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Machine-validate a human COCO export and publish review overlays."""

    pilot = Path(pilot_dir).expanduser().resolve()
    annotations_file = Path(annotations_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not pilot.is_dir():
        raise FileNotFoundError(f"pilot directory does not exist: {pilot}")
    if destination.is_relative_to(pilot):
        raise ValueError("validation output must be outside the pilot package")
    pilot_manifest_path = pilot / "manifest.json"
    pilot_manifest = load_json_object(
        pilot_manifest_path,
        label="pilot manifest",
    )
    _verify_pilot(pilot, pilot_manifest)
    human_coco = load_json_object(
        annotations_file,
        label="human COCO annotations",
    )
    validated = _validate_human_coco(
        pilot=pilot,
        pilot_manifest=pilot_manifest,
        human_coco=human_coco,
    )
    frozen_hashes = {
        pilot_manifest_path: sha256_file(pilot_manifest_path),
        annotations_file: sha256_file(annotations_file),
        **{
            pilot / "images" / record["file_name"]: record[
                "source_image_sha256"
            ]
            for record in pilot_manifest["images"]
        },
    }

    def build_staging(staging: Path) -> dict[str, Any]:
        report = _materialize_validation(
            staging=staging,
            pilot=pilot,
            pilot_manifest_path=pilot_manifest_path,
            pilot_manifest=pilot_manifest,
            annotations_file=annotations_file,
            human_coco=human_coco,
            validated=validated,
        )
        for path, digest in frozen_hashes.items():
            if sha256_file(path) != digest:
                raise ValueError(
                    f"validation input changed during publication: {path}"
                )
        return report

    return publish_new_directory(
        destination,
        build_staging=build_staging,
    )


def _verify_pilot(pilot: Path, manifest: dict[str, Any]) -> None:
    summary = manifest.get("summary")
    stored_hashes = manifest.get("artifact_hashes")
    if (
        manifest.get("schema_version") != PILOT_SCHEMA_VERSION
        or manifest.get("mode") != PILOT_MODE
        or not isinstance(summary, dict)
        or summary.get("images") != 20
        or summary.get("human_annotation_status") != "pending"
        or summary.get("training_dataset_ready") is not False
        or not isinstance(stored_hashes, dict)
        or not isinstance(manifest.get("images"), list)
        or len(manifest["images"]) != 20
    ):
        raise ValueError("pilot manifest does not pass the validation contract")
    observed_files = {
        path.relative_to(pilot).as_posix()
        for path in pilot.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    if observed_files != set(stored_hashes):
        raise ValueError("pilot artifact set differs from its manifest")
    for relative, expected in stored_hashes.items():
        if sha256_file(pilot / relative) != expected:
            raise ValueError(f"pilot artifact SHA-256 differs: {relative}")


def _validate_human_coco(
    *,
    pilot: Path,
    pilot_manifest: dict[str, Any],
    human_coco: dict[str, Any],
) -> dict[str, Any]:
    expected_images = {
        record["file_name"]: record for record in pilot_manifest["images"]
    }
    raw_images = human_coco.get("images")
    if not isinstance(raw_images, list) or len(raw_images) != len(expected_images):
        raise ValueError("human COCO must contain all 20 pilot images")
    images_by_id: dict[int, dict[str, Any]] = {}
    observed_files: set[str] = set()
    for image in raw_images:
        if not isinstance(image, dict):
            raise ValueError("human COCO images must be objects")
        image_id = _integer(image.get("id"), "image id")
        file_name = image.get("file_name")
        if (
            not isinstance(file_name, str)
            or file_name not in expected_images
            or image_id in images_by_id
            or file_name in observed_files
        ):
            raise ValueError("human COCO image identity differs from the pilot")
        expected = expected_images[file_name]
        if (
            image.get("width") != expected["width"]
            or image.get("height") != expected["height"]
        ):
            raise ValueError(f"human COCO image dimensions differ for {file_name}")
        images_by_id[image_id] = image
        observed_files.add(file_name)
    if observed_files != set(expected_images):
        raise ValueError("human COCO image files differ from the pilot")
    categories_by_id = _validate_categories(human_coco)
    raw_annotations = human_coco.get("annotations")
    if not isinstance(raw_annotations, list) or not raw_annotations:
        raise ValueError("human COCO annotations must be a non-empty list")
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    masks_by_image: dict[int, list[np.ndarray]] = defaultdict(list)
    seen_annotation_ids: set[int] = set()
    seen_masks: set[tuple[int, int, bytes]] = set()
    class_instances: Counter[str] = Counter()
    rectangle_count = 0
    for annotation in raw_annotations:
        if not isinstance(annotation, dict):
            raise ValueError("human COCO annotations must be objects")
        annotation_id = _integer(annotation.get("id"), "annotation id")
        image_id = _integer(annotation.get("image_id"), "annotation image_id")
        category_id = _integer(
            annotation.get("category_id"),
            "annotation category_id",
        )
        if (
            annotation_id in seen_annotation_ids
            or image_id not in images_by_id
            or category_id not in categories_by_id
            or bool(annotation.get("iscrowd", 0))
        ):
            raise ValueError("human COCO annotation identity is invalid")
        seen_annotation_ids.add(annotation_id)
        image = images_by_id[image_id]
        height = _integer(image.get("height"), "image height")
        width = _integer(image.get("width"), "image width")
        _validate_bbox(annotation.get("bbox"), width=width, height=height)
        _validate_area(annotation.get("area"))
        _validate_polygon_bounds(
            annotation.get("segmentation"),
            width=width,
            height=height,
        )
        mask = decode_coco_segmentation(
            annotation.get("segmentation"),
            height=height,
            width=width,
        )
        if is_rectangle_like_mask(mask):
            rectangle_count += 1
            raise ValueError(
                f"annotation {annotation_id} contains a rectangle-like mask"
            )
        mask_key = (image_id, category_id, np.packbits(mask).tobytes())
        if mask_key in seen_masks:
            raise ValueError(f"annotation {annotation_id} duplicates another mask")
        seen_masks.add(mask_key)
        annotations_by_image[image_id].append(annotation)
        masks_by_image[image_id].append(mask)
        class_instances[categories_by_id[category_id]] += 1
    for image_id, image in images_by_id.items():
        file_name = str(image["file_name"])
        expected_class = expected_images[file_name]["expected_class"]
        observed_classes = {
            categories_by_id[
                _integer(annotation["category_id"], "annotation category_id")
            ]
            for annotation in annotations_by_image[image_id]
        }
        if not annotations_by_image[image_id]:
            raise ValueError(f"human annotation is missing for image {file_name}")
        if expected_class not in observed_classes:
            raise ValueError(
                f"expected class is missing from human annotation: {file_name}"
            )
    if set(class_instances) != set(FINAL_CLASS_ORDER):
        raise ValueError("human annotations do not represent every pilot class")
    maximum_instances = max(map(len, annotations_by_image.values()))
    if maximum_instances > MAX_INSTANCES_PER_IMAGE:
        raise ValueError("human annotation exceeds model query capacity")
    return {
        "annotations_by_image": annotations_by_image,
        "categories_by_id": categories_by_id,
        "class_instances": class_instances,
        "expected_images": expected_images,
        "images_by_id": images_by_id,
        "masks_by_image": masks_by_image,
        "maximum_instances": maximum_instances,
        "rectangle_count": rectangle_count,
    }


def _materialize_validation(
    *,
    staging: Path,
    pilot: Path,
    pilot_manifest_path: Path,
    pilot_manifest: dict[str, Any],
    annotations_file: Path,
    human_coco: dict[str, Any],
    validated: dict[str, Any],
) -> dict[str, Any]:
    overlays = staging / "overlays"
    overlays.mkdir(parents=True)
    overlay_records: list[dict[str, Any]] = []
    categories_by_id = validated["categories_by_id"]
    for image_id in sorted(validated["images_by_id"]):
        image_record = validated["images_by_id"][image_id]
        file_name = str(image_record["file_name"])
        image_path = pilot / "images" / file_name
        expected = validated["expected_images"][file_name]
        if sha256_file(image_path) != expected["source_image_sha256"]:
            raise ValueError(f"pilot image SHA-256 differs: {file_name}")
        image = read_image(image_path)
        annotations = validated["annotations_by_image"][image_id]
        masks = validated["masks_by_image"][image_id]
        labels = [
            (
                f"{categories_by_id[annotation['category_id']]} "
                f"instance={annotation['id']}"
            )
            for annotation in annotations
        ]
        rendered = render_mask_comparison(
            image,
            masks,
            labels,
            heading="HUMAN INSTANCE ANNOTATION - REVIEW REQUIRED",
        )
        overlay_name = f"{Path(file_name).stem}.png"
        overlay_sha256 = write_png(overlays / overlay_name, rendered)
        overlay_records.append(
            {
                "annotations": len(annotations),
                "expected_class": expected["expected_class"],
                "file_name": file_name,
                "overlay": f"overlays/{overlay_name}",
                "overlay_sha256": overlay_sha256,
                "review_status": "pending",
            }
        )
    write_json(staging / "validated_annotations.json", human_coco)
    _write_overlay_review(staging / "overlay_review.csv", overlay_records)
    summary = {
        "annotations": sum(validated["class_instances"].values()),
        "classes": len(FINAL_CLASS_ORDER),
        "exact_rectangle_masks": validated["rectangle_count"],
        "human_overlay_review_pending": True,
        "images": len(validated["images_by_id"]),
        "machine_validation_passed": True,
        "maximum_instances_per_image": validated["maximum_instances"],
        "training_dataset_ready": False,
    }
    report: dict[str, Any] = {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "mode": VALIDATION_MODE,
        "evidence": {
            "human_annotations": _evidence(annotations_file),
            "pilot_manifest": _evidence(pilot_manifest_path),
        },
        "taxonomy": {
            "class_order": list(FINAL_CLASS_ORDER),
            "class_instances": {
                name: validated["class_instances"][name]
                for name in FINAL_CLASS_ORDER
            },
        },
        "overlays": overlay_records,
        "summary": summary,
        "remaining_gates": [
            "review every human annotation overlay",
            "record zero unresolved or quarantined pilot images",
            "pass the controlled-overfit mask AP50 gate",
        ],
        "source_pilot_summary": pilot_manifest["summary"],
    }
    (staging / "summary.md").write_text(
        _render_summary(report),
        encoding="utf-8",
        newline="\n",
    )
    report["artifact_hashes"] = artifact_hashes(
        staging,
        excluded_names={"validation_report.json"},
    )
    write_json(staging / "validation_report.json", report)
    return report


def _validate_categories(coco: dict[str, Any]) -> dict[int, str]:
    raw = coco.get("categories")
    if not isinstance(raw, list) or len(raw) != len(FINAL_CLASS_ORDER):
        raise ValueError("human COCO must contain exactly three categories")
    categories: dict[int, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("human COCO categories must be objects")
        category_id = _integer(item.get("id"), "category id")
        name = item.get("name")
        if (
            not isinstance(name, str)
            or name not in FINAL_CLASS_ORDER
            or category_id in categories
            or name in categories.values()
        ):
            raise ValueError("human COCO category identity is invalid")
        categories[category_id] = name
    if set(categories.values()) != set(FINAL_CLASS_ORDER):
        raise ValueError("human COCO categories differ from the pilot taxonomy")
    return categories


def _validate_bbox(value: Any, *, width: int, height: int) -> None:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            for item in value
        )
    ):
        raise ValueError("annotation bbox must contain four finite numbers")
    x, y, bbox_width, bbox_height = map(float, value)
    if (
        x < 0
        or y < 0
        or bbox_width <= 0
        or bbox_height <= 0
        or x + bbox_width > width + 1
        or y + bbox_height > height + 1
    ):
        raise ValueError("annotation bbox is outside its image")


def _validate_area(value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("annotation area must be a positive finite number")


def _validate_polygon_bounds(value: Any, *, width: int, height: int) -> None:
    if not isinstance(value, list):
        return
    for polygon in value:
        if not isinstance(polygon, list):
            raise ValueError("polygon segmentation must contain coordinate lists")
        for index in range(0, len(polygon), 2):
            if (
                index + 1 >= len(polygon)
                or float(polygon[index]) < 0
                or float(polygon[index]) > width
                or float(polygon[index + 1]) < 0
                or float(polygon[index + 1]) > height
            ):
                raise ValueError("polygon coordinate is outside its image")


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


def _write_overlay_review(
    path: Path,
    overlays: list[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ("file_name", "expected_class", "annotations", "decision", "notes")
        )
        for item in overlays:
            writer.writerow(
                (
                    item["file_name"],
                    item["expected_class"],
                    item["annotations"],
                    "pending",
                    "",
                )
            )


def _render_summary(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Stage-B Human Instance Annotation Validation",
        "",
        "## Status",
        "",
        "- Machine validation: PASSED",
        "- Human overlay review: PENDING",
        "- Training dataset ready: NO",
        "",
        "## Counts",
        "",
        f"- Images: {summary['images']}",
        f"- Human instances: {summary['annotations']}",
        (
            "- Maximum instances in one image: "
            f"{summary['maximum_instances_per_image']}"
        ),
        "",
        "## Class Instances",
        "",
        "| Class | Instances |",
        "|---|---:|",
    ]
    for name, count in report["taxonomy"]["class_instances"].items():
        lines.append(f"| {name} | {count} |")
    lines.extend(
        (
            "",
            "Review every file in `overlays/` and record the decision in "
            "`overlay_review.csv`.",
            "",
        )
    )
    return "\n".join(lines)
