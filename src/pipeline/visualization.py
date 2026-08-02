"""Render the original frame with detections overlaid — semi-transparent
segmentation masks, bounding boxes, class name, and confidence"""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np

from src.pipeline.instance_color import instance_color_bgr
from src.pipeline.schemas import DetectionResult

MASK_ALPHA = 0.45
JPEG_QUALITY = 85


def _line_width(frame_bgr: np.ndarray) -> int:

    return max(round(sum(frame_bgr.shape[:2]) / 2 * 0.003), 2)


def render_annotated_image(
    frame_bgr: np.ndarray,
    detections: list[DetectionResult],
    records: list[dict[str, Any]],
) -> str:

    line_width = _line_width(frame_bgr)
    font_scale = line_width / 3
    font_thickness = max(line_width - 1, 1)
    pad = max(round(line_width * 1.2), 3)
    h, w = frame_bgr.shape[:2]
    print(
        f"[ANNOTATION SCALE] resolution={w}x{h} line_width={line_width} "
        f"font_scale={font_scale:.3f} font_thickness={font_thickness} pad={pad}"
    )

    annotated = frame_bgr.astype(np.float32).copy()
    for det, record in zip(detections, records):
        colour = instance_color_bgr(record["id"])
        mask = det.mask.astype(bool)
        annotated[mask] = annotated[mask] * (1 - MASK_ALPHA) + np.array(colour, dtype=np.float32) * MASK_ALPHA
    annotated = annotated.astype(np.uint8)

    for det, record in zip(detections, records):
        colour = instance_color_bgr(record["id"])
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, line_width)

        label = f"{det.class_name} {det.confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        label_y1 = max(0, y1 - text_h - baseline - pad)
        cv2.rectangle(annotated, (x1, label_y1), (x1 + text_w + pad * 2, y1), colour, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + pad, y1 - baseline - pad // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError("Failed to encode annotated preview image")
    return f"data:image/jpeg;base64,{base64.b64encode(buf).decode('ascii')}"
