"""Tests for the Track A traditional CV baseline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.models.baseline.traditional_cv import TraditionalDetection, detect

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_dark_stripe_yields_crack_detection(config: dict) -> None:
    # Grey road surface with a long thin dark horizontal stripe (a "crack").
    frame = np.full((640, 640, 3), 140, dtype=np.uint8)
    cv2.rectangle(frame, (100, 315), (540, 330), (30, 30, 30), thickness=-1)

    detections = detect(frame, config)

    cracks = [d for d in detections if d.class_name == "crack"]
    assert len(cracks) >= 1
    for det in cracks:
        assert isinstance(det, TraditionalDetection)
        assert det.aspect_ratio > config["traditional_cv"]["min_crack_aspect_ratio"]


def test_blank_frame_yields_zero_detections(config: dict) -> None:
    frame = np.full((640, 640, 3), 140, dtype=np.uint8)
    assert detect(frame, config) == []


def test_large_dark_blob_yields_pothole_detection(config: dict) -> None:
    frame = np.full((640, 640, 3), 140, dtype=np.uint8)
    # Real potholes have rough interior texture, so Canny fires inside the
    # blob as well as on its rim — a flat-coloured disc would only yield a
    # thin outline ring below the min_pothole_area threshold.
    rng = np.random.default_rng(7)
    coarse = rng.integers(0, 120, (80, 80, 3), dtype=np.uint8)
    texture = cv2.resize(coarse, (640, 640), interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((640, 640), dtype=np.uint8)
    cv2.circle(mask, (320, 320), 80, 255, thickness=-1)
    frame[mask > 0] = texture[mask > 0]

    detections = detect(frame, config)

    potholes = [d for d in detections if d.class_name == "pothole"]
    assert len(potholes) >= 1
    for det in potholes:
        assert det.area > config["traditional_cv"]["min_pothole_area"]
        assert det.aspect_ratio < config["traditional_cv"]["max_pothole_aspect_ratio"]
