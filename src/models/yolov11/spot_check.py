"""Visual spot-check helpers for YOLOv11 segmentation predictions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.pipeline.schemas import DetectionResult


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MASK_COLOUR = np.array([0, 0, 255], dtype=np.uint8)
BOX_COLOUR = (0, 255, 255)


class FramePredictor(Protocol):
    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """Predict detections for one BGR frame."""


def run_visual_spot_check(
    predictor: FramePredictor,
    image_dir: str | Path,
    output_dir: str | Path,
    *,
    max_images: int | None = 10,
) -> list[dict]:
    """Run predictor on sample images and write annotated preview frames."""

    source_dir = Path(image_dir)
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict] = []
    for image_path in _iter_image_paths(source_dir, max_images=max_images):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Failed to read image: {image_path}")

        detections = predictor.predict_frame(frame)
        annotated = _draw_detections(frame, detections)
        output_path = destination_dir / f"{image_path.stem}_spot_check.jpg"
        cv2.imwrite(str(output_path), annotated)
        summary.append(
            {
                "image": image_path.name,
                "output": str(output_path),
                "detections": len(detections),
                "classes": dict(
                    Counter(detection.class_name for detection in detections)
                ),
            }
        )

    return summary


def _iter_image_paths(image_dir: Path, *, max_images: int | None) -> list[Path]:
    image_paths = [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if max_images is None:
        return image_paths
    return image_paths[:max_images]


def _draw_detections(
    frame_bgr: np.ndarray,
    detections: list[DetectionResult],
) -> np.ndarray:
    annotated = frame_bgr.copy()
    overlay = annotated.copy()

    for detection in detections:
        mask = detection.mask.astype(bool)
        if mask.shape == annotated.shape[:2]:
            overlay[mask] = (
                0.55 * overlay[mask].astype(np.float32) + 0.45 * MASK_COLOUR
            ).astype(np.uint8)

        x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), BOX_COLOUR, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        cv2.putText(
            overlay,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            BOX_COLOUR,
            1,
            cv2.LINE_AA,
        )

    return overlay
