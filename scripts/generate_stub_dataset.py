"""Generate the Day 0 stub COCO segmentation dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


CLASSES = ["D00", "D01", "D0w0", "D10", "D11", "D20", "D40", "D43", "D44", "D50"]
IMAGE_SIZE = 640


def _polygon_bbox(polygon: list[float]) -> list[float]:
    xs = polygon[0::2]
    ys = polygon[1::2]
    return [
        float(min(xs)),
        float(min(ys)),
        float(max(xs) - min(xs)),
        float(max(ys) - min(ys)),
    ]


def _make_polygon(
    rng: np.random.Generator,
    centre_x: int,
    centre_y: int,
    radius: int,
) -> list[float]:
    polygon: list[float] = []
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        jittered_radius = radius + int(rng.integers(-10, 11))
        x = float(centre_x + jittered_radius * np.cos(angle))
        y = float(centre_y + jittered_radius * np.sin(angle))
        polygon.extend([round(x, 2), round(y, 2)])
    return polygon


def generate_stub_dataset(output_dir: str = "data/stub", n_images: int = 20, seed: int = 42) -> None:
    """Create 20 synthetic images and one COCO polygon annotation file."""

    rng = np.random.default_rng(seed)
    stub_dir = Path(output_dir)
    images_dir = stub_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict] = []
    annotations: list[dict] = []
    annotation_id = 1

    for image_id in range(n_images):
        noise = rng.integers(-10, 11, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.int16)
        frame = np.clip(120 + noise, 0, 255).astype(np.uint8)
        file_name = f"stub_{image_id:03d}.jpg"
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
            }
        )

        forced_class = image_id % len(CLASSES)
        random_class = int(rng.integers(0, len(CLASSES)))
        for class_id in {forced_class, random_class}:
            centre_x = int(rng.integers(100, IMAGE_SIZE - 100))
            centre_y = int(rng.integers(100, IMAGE_SIZE - 100))
            radius = int(rng.integers(20, 61))
            polygon = _make_polygon(rng, centre_x, centre_y, radius)
            bbox = _polygon_bbox(polygon)
            area = float(bbox[2] * bbox[3])
            points = np.array(
                [(polygon[i], polygon[i + 1]) for i in range(0, len(polygon), 2)],
                dtype=np.int32,
            )
            overlay = frame.copy()
            cv2.fillPoly(overlay, [points], color=(60, 80, 220))
            frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
            cv2.polylines(frame, [points], isClosed=True, color=(255, 255, 255), thickness=2)
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": int(class_id),
                    "segmentation": [polygon],
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        cv2.imwrite(str(images_dir / file_name), frame)

    coco = {
        "info": {"description": "Stub dataset for parallel-track development"},
        "licenses": [],
        "categories": [
            {"id": class_id, "name": class_name, "supercategory": "damage"}
            for class_id, class_name in enumerate(CLASSES)
        ],
        "images": images,
        "annotations": annotations,
    }

    with (stub_dir / "instances.json").open("w", encoding="utf-8") as coco_file:
        json.dump(coco, coco_file, indent=2)

    print(f"[ok] Stub dataset: {len(images)} images, {len(annotations)} annotations")


if __name__ == "__main__":
    generate_stub_dataset(sys.argv[1] if len(sys.argv) > 1 else "data/stub")
