"""Compute road damage severity scores."""

import numpy as np

def compute_severity(
    mask_area_px: int,
    confidence: float,
    frame_shape: tuple,
    *,
    scale_factor: float,
    low_threshold: float,
    high_threshold: float,
) -> dict:

    h, w = frame_shape
    max_area = h * w
    raw = (mask_area_px / max_area) * confidence
    score = float(np.clip(raw * scale_factor, 0, 1))

    if score < low_threshold:
        label, colour = "LOW", "#2ecc71"
    elif score < high_threshold:
        label, colour = "MEDIUM", "#f39c12"
    else:
        label, colour = "HIGH", "#e74c3c"

    return {"score": round(score, 4), "label": label, "colour": colour}