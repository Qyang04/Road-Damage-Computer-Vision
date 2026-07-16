"""Traditional computer vision road damage detector.

Track A5. Otsu/adaptive thresholding + median-adaptive Canny + morphology +
connected-component shape rules. Deliberately simple — this baseline exists
to quantify how far classical CV falls short of the deep models, per the
report's problem statement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class TraditionalDetection:
    bbox: tuple  # (x, y, w, h) pixels
    class_name: str  # "crack" | "pothole"
    aspect_ratio: float
    area: int


def detect(frame_bgr: np.ndarray, config: dict) -> List[TraditionalDetection]:
    """Detect crack/pothole candidates in a single BGR frame."""
    cfg = config["traditional_cv"]

    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(grey, (cfg["gaussian_kernel"],) * 2, 0)

    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if binary.sum() / (binary.size * 255) > 0.5:
        # Otsu flooded the frame (low-contrast road surface) — fall back to
        # locally adaptive thresholding.
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, cfg["otsu_fallback_block_size"], 2,
        )

    median = np.median(blur)
    low_t = int(max(0, cfg["canny_low_ratio"] * median))
    high_t = int(min(255, cfg["canny_high_ratio"] * median))
    edges = cv2.Canny(blur, low_t, high_t)

    kernel = np.ones((cfg["morph_kernel"],) * 2, np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed)

    detections: List[TraditionalDetection] = []
    for i in range(1, n_labels):
        x, y, w, h, area = stats[i]
        if area < 200:
            continue
        ar = w / max(h, 1)
        # Elongated components read as cracks; compact large ones as potholes.
        if ar > cfg["min_crack_aspect_ratio"] and area < cfg["max_crack_area"]:
            cls = "crack"
        elif ar < cfg["max_pothole_aspect_ratio"] and area > cfg["min_pothole_area"]:
            cls = "pothole"
        else:
            continue
        detections.append(
            TraditionalDetection(
                bbox=(int(x), int(y), int(w), int(h)),
                class_name=cls,
                aspect_ratio=float(ar),
                area=int(area),
            )
        )
    return detections
