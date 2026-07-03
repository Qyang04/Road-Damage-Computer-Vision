"""Shared pipeline contracts used across all model and downstream tracks."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DetectionResult:
    """Per-frame model output consumed by geotagging, evaluation, and dashboard code."""

    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    mask_area: int
    mask: np.ndarray
    severity: dict
