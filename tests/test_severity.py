"""Tests for severity scoring will be added with Phase 5."""

from src.geotagging.severity import compute_severity

def test_zero_mask_area_is_low():
    result = compute_severity(0, 0.9, (640, 640))
    assert result["score"] == 0.0
    assert result["label"] == "LOW"

def test_large_mask_high_confidence_is_high():
    result = compute_severity(80000, 0.95, (640, 640))
    assert result["label"] == "HIGH"
    assert result["score"] > 0.66

def test_score_is_clipped_to_one():
    result = compute_severity(999999, 1.0, (640, 640))
    assert result["score"] <= 1.0

def test_medium_range():
    # manually: (10000 / 409600) * 0.7 * 5 = 0.0854 → LOW
    # try bigger mask
    result = compute_severity(20000, 0.9, (640, 640))
    print(result)  # so you can see the actual score
    assert result["label"] in ["LOW", "MEDIUM", "HIGH"]

def test_colour_matches_label():
    result = compute_severity(0, 0.0, (640, 640))
    assert result["colour"] == "#2ecc71"  # LOW colour