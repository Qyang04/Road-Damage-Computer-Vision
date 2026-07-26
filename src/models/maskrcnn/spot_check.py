"""C5 visual spot-check for Mask R-CNN predictions.

Runs the predictor over review images and writes annotated previews so masks
can be eyeballed before CP3 handoff. Alligator cracks and potholes get called
out separately in the summary — those are the
irregular shapes where two-stage segmentation is expected to beat YOLO's
prototype masks, so they are what the human check should focus on.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.pipeline.schemas import DetectionResult


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
FOCUS_CLASSES = ("Alligator Crack", "Pothole")
MASK_COLOUR = np.array([0, 0, 255], dtype=np.uint8)
BOX_COLOUR = (0, 255, 255)
FOCUS_BOX_COLOUR = (0, 128, 255)


class FramePredictor(Protocol):
    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """Predict detections for one BGR frame."""


def run_spot_check(
    predictor: FramePredictor,
    image_dir: str | Path,
    output_dir: str | Path,
    *,
    max_images: int | None = 10,
) -> list[dict]:
    """Annotate up to ``max_images`` test frames and summarise per image.

    Each summary row carries a ``focus`` list of ``(class_name, confidence,
    mask_area)`` tuples for alligator-crack/pothole hits — the rows worth
    pulling up for the visual pass.
    """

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
                "focus": [
                    (
                        detection.class_name,
                        round(detection.confidence, 3),
                        detection.mask_area,
                    )
                    for detection in detections
                    if detection.class_name in FOCUS_CLASSES
                ],
            }
        )

    return summary


def print_summary(summary: list[dict]) -> None:
    """Print one line per image, then the focus-class rows to inspect first."""

    for row in summary:
        print(f"{row['image']}: {row['detections']} detections {row['classes']}")
    focus_rows = [
        (row["image"], name, conf, area)
        for row in summary
        for name, conf, area in row["focus"]
    ]
    if not focus_rows:
        print(
            "No Alligator Crack/Pothole detections found — "
            "widen max_images before signing off C5."
        )
        return
    print(
        f"\n{len(focus_rows)} Alligator Crack/Pothole "
        "detections to visually verify:"
    )
    for image, name, conf, area in focus_rows:
        print(f"  {image} | {name} | conf={conf:.2f} | mask_area={area}")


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

    for detection in detections:
        mask = detection.mask.astype(bool)
        if mask.shape == annotated.shape[:2]:
            annotated[mask] = (
                0.55 * annotated[mask].astype(np.float32) + 0.45 * MASK_COLOUR
            ).astype(np.uint8)

        box_colour = (
            FOCUS_BOX_COLOUR
            if detection.class_name in FOCUS_CLASSES
            else BOX_COLOUR
        )
        x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_colour, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        cv2.putText(
            annotated,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_colour,
            1,
            cv2.LINE_AA,
        )

    return annotated


def main(argv: list[str] | None = None) -> int:
    """Run C5 against the trained phase-2 weights (needs mmdet + a GPU)."""

    import argparse

    import yaml

    from src.models.maskrcnn.predictor import MaskRCNNPredictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", default="runs/maskrcnn/phase2/model_final.pth"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image-dir", default=None,
                        help="Defaults to <paths.data_splits>/test/images.")
    parser.add_argument(
        "--output-dir", default="outputs/detections/maskrcnn_spot_check"
    )
    parser.add_argument("--max-images", type=int, default=10)
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Overrides config.yaml's maskrcnn.score_threshold for this run.",
    )
    args = parser.parse_args(argv)

    with Path(args.config).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    image_dir = args.image_dir or str(
        Path(config["paths"]["data_splits"]) / "test" / "images"
    )
    predictor = MaskRCNNPredictor(
        args.weights, config, score_threshold=args.score_threshold
    )
    summary = run_spot_check(
        predictor, image_dir, args.output_dir, max_images=args.max_images
    )
    print_summary(summary)
    print(f"\nAnnotated previews written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
