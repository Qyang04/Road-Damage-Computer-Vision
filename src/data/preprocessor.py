"""Preprocess road images and dashcam frames.

Track A4. Blur detection, aspect-ratio-preserving letterbox resize, and
ImageNet normalisation. Consumed by the CP5 video pipeline and by both
model tracks.
"""

from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def is_blurry(frame: np.ndarray, threshold: float = 100) -> bool:
    """True when the variance of the Laplacian falls below ``threshold``."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(grey, cv2.CV_64F).var() < threshold


def letterbox_resize(frame: np.ndarray, target: int = 640) -> np.ndarray:
    """Resize with aspect-ratio-preserving padding (grey letterbox)."""
    h, w = frame.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    pad_top = (target - new_h) // 2
    pad_left = (target - new_w) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return canvas


def normalise(frame: np.ndarray) -> np.ndarray:
    """BGR uint8 frame -> float32 RGB, ImageNet mean/std normalised."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (rgb - IMAGENET_MEAN) / IMAGENET_STD
