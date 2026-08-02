"""Tests for severity scoring."""

from src.geotagging.severity import compute_severity

SCALE = 27
LOW = 0.20
HIGH = 0.35


def test_zero_mask_area_is_low():
    result = compute_severity(0, 0.9, (640, 640), scale_factor=SCALE, low_threshold=LOW, high_threshold=HIGH)
    assert result["score"] == 0.0
    assert result["label"] == "LOW"

def test_large_mask_high_confidence_is_high():
    result = compute_severity(80000, 0.95, (640, 640), scale_factor=SCALE, low_threshold=LOW, high_threshold=HIGH)
    assert result["label"] == "HIGH"
    assert result["score"] > HIGH

def test_score_is_clipped_to_one():
    result = compute_severity(999999, 1.0, (640, 640), scale_factor=SCALE, low_threshold=LOW, high_threshold=HIGH)
    assert result["score"] <= 1.0

def test_medium_range():
    result = compute_severity(206084, 0.4672570526599884, (3024, 4032), scale_factor=SCALE, low_threshold=LOW, high_threshold=HIGH)
    assert result["label"] == "MEDIUM"
    assert LOW <= result["score"] < HIGH

def test_colour_matches_label():
    result = compute_severity(0, 0.0, (640, 640), scale_factor=SCALE, low_threshold=LOW, high_threshold=HIGH)
    assert result["colour"] == "#2ecc71"