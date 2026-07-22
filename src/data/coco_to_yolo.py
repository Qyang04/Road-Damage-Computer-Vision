"""Convert COCO polygon annotations to Ultralytics YOLO segmentation format."""

from __future__ import annotations

import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def coco_to_yolo_seg(
    coco_json_path: str | Path, labels_out_dir: str | Path
) -> list[Path]:
    """Write one YOLO segmentation label file per COCO image.

    YOLO segmentation rows use:
    ``class_id x1 y1 x2 y2 ...``
    where polygon coordinates are normalized to the source image width and height.
    """

    coco_path = Path(coco_json_path)
    output_dir = Path(labels_out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with coco_path.open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)

    images_by_id = {image["id"]: image for image in coco.get("images", [])}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        image_id = annotation["image_id"]
        if image_id not in images_by_id:
            raise ValueError(
                f"Annotation {annotation.get('id')} references unknown image {image_id}"
            )
        annotations_by_image[image_id].append(annotation)

    written_files: list[Path] = []
    total_clamped_points = 0
    for image in coco.get("images", []):
        image_id = image["id"]
        width = float(image["width"])
        height = float(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError(
                f"Image {image_id} has invalid dimensions {width}x{height}"
            )

        lines: list[str] = []
        for annotation in annotations_by_image.get(image_id, []):
            class_id = int(annotation["category_id"])
            segmentation = annotation.get("segmentation", [])
            if not isinstance(segmentation, list):
                raise ValueError(
                    f"Annotation {annotation.get('id')} uses unsupported non-polygon segmentation"
                )

            for polygon in segmentation:
                normalised_polygon, n_clamped = _normalise_polygon(
                    polygon=polygon,
                    width=width,
                    height=height,
                    annotation_id=annotation.get("id"),
                )
                total_clamped_points += n_clamped
                lines.append(f"{class_id} {' '.join(normalised_polygon)}")

        label_path = output_dir / f"{Path(image['file_name']).stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")
        written_files.append(label_path)

    if total_clamped_points:
        print(
            f"[i] {coco_path}: clamped {total_clamped_points} polygon point(s) "
            "that were slightly outside image bounds (export rounding noise)"
        )

    return written_files


def generate_dataset_yaml(
    splits_dir: str | Path,
    class_names: list[str],
    output_path: str | Path,
) -> Path:
    """Generate the dataset YAML consumed by Ultralytics training."""

    yaml_path = Path(output_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_config = {
        "path": str(Path(splits_dir).resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    yaml_path.write_text(
        yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8"
    )
    return yaml_path


def prepare_yolo_split_dataset(
    splits_dir: str | Path,
    class_names: list[str],
    output_path: str | Path | None = None,
    *,
    split_names: tuple[str, ...] = ("train", "val", "test"),
) -> Path:
    """Prepare a Track-A COCO split directory for Ultralytics training.

    Track A writes ``{split}/annotations.json`` and ``{split}/images``. YOLO
    segmentation also needs a sibling ``{split}/labels`` directory containing
    one normalized polygon ``.txt`` file per image.
    """

    root = Path(splits_dir)
    for split_name in split_names:
        split_dir = root / split_name
        annotations_path = split_dir / "annotations.json"
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"

        if not annotations_path.is_file():
            raise FileNotFoundError(
                f"CP1 real dataset is not ready: expected {annotations_path}"
            )
        if not images_dir.is_dir():
            raise FileNotFoundError(
                f"CP1 real dataset is not ready: expected {images_dir}"
            )

        if labels_dir.exists():
            shutil.rmtree(labels_dir)
        coco_to_yolo_seg(annotations_path, labels_dir)

    return generate_dataset_yaml(
        root,
        class_names,
        output_path or root / "dataset.yaml",
    )


def prepare_yolo_stub_dataset(
    stub_dir: str | Path,
    output_dir: str | Path,
    class_names: list[str],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    """Prepare the Day 0 stub COCO dataset in Ultralytics split layout."""

    source_dir = Path(stub_dir)
    yolo_dir = Path(output_dir)
    coco_json_path = source_dir / "instances.json"
    source_images_dir = source_dir / "images"
    flat_labels_dir = yolo_dir / "_labels_all"

    with coco_json_path.open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)

    image_names = sorted(image["file_name"] for image in coco.get("images", []))
    if not image_names:
        raise ValueError(f"No images found in {coco_json_path}")

    for split in ("train", "val", "test"):
        (yolo_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (yolo_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    coco_to_yolo_seg(coco_json_path, flat_labels_dir)
    split_image_names = _split_image_names(
        image_names,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    for split, names in split_image_names.items():
        for image_name in names:
            image_source = source_images_dir / image_name
            if not image_source.is_file():
                raise FileNotFoundError(f"Missing stub image: {image_source}")

            image_destination = yolo_dir / split / "images" / image_name
            label_destination = (
                yolo_dir / split / "labels" / f"{Path(image_name).stem}.txt"
            )
            label_source = flat_labels_dir / label_destination.name

            shutil.copy2(image_source, image_destination)
            shutil.copy2(label_source, label_destination)

    shutil.rmtree(flat_labels_dir)
    return generate_dataset_yaml(yolo_dir, class_names, yolo_dir / "dataset.yaml")


def _normalise_polygon(
    polygon: list[float],
    width: float,
    height: float,
    annotation_id: int | None,
) -> tuple[list[str], int]:
    """Normalise one polygon's coordinates to [0, 1], clamping at the edges.

    Real exported datasets (Roboflow's COCO Segmentation export included)
    can have polygon points that land a fraction of a pixel outside the
    image due to rounding during resize/export — e.g. x=642.0 on a
    640-wide image. That's export noise, not corrupt data, so out-of-
    bounds points are clamped to the image bounds rather than rejected.
    Non-finite coordinates and zero-area (degenerate) polygons are still
    rejected outright — those indicate genuinely corrupt annotations, not
    export rounding. Returns the normalised coordinates plus how many
    points needed clamping, so the caller can report it rather than hide
    it silently.
    """
    if len(polygon) % 2 != 0:
        raise ValueError(
            f"Annotation {annotation_id} polygon must contain an even number of values"
        )
    if len(polygon) < 6:
        raise ValueError(
            f"Annotation {annotation_id} polygon must contain at least three x/y points"
        )

    points: list[tuple[float, float]] = []
    n_clamped = 0
    for index in range(0, len(polygon), 2):
        x = float(polygon[index])
        y = float(polygon[index + 1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(
                f"Annotation {annotation_id} polygon contains non-finite coordinates"
            )
        clamped_x = min(max(x, 0.0), width)
        clamped_y = min(max(y, 0.0), height)
        if clamped_x != x or clamped_y != y:
            n_clamped += 1
        points.append((clamped_x, clamped_y))

    if _polygon_area(points) <= 0.0:
        raise ValueError(f"Annotation {annotation_id} polygon has zero-area geometry")

    normalised: list[str] = []
    for x, y in points:
        normalised.extend([f"{x / width:.6f}", f"{y / height:.6f}"])

    return normalised, n_clamped


def _polygon_area(points: list[tuple[float, float]]) -> float:
    doubled_area = sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )
    return abs(doubled_area) / 2.0


def _split_image_names(
    image_names: list[str],
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    shuffled = list(image_names)
    random.Random(seed).shuffle(shuffled)

    train_count = int(len(shuffled) * train_ratio)
    val_count = int(len(shuffled) * val_ratio)
    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count : train_count + val_count],
        "test": shuffled[train_count + val_count :],
    }
