"""Tests for spatial clustering will be added with Phase 5."""

from src.geotagging.clusterer import cluster_detections

def make_record(lat, lon, score, label="LOW"):
    return {
        "lat": lat,
        "lon": lon,
        "severity": {"score": score, "label": label, "colour": "#2ecc71"},
        "class_name": "D40",
        "confidence": 0.8,
    }

def test_empty_input():
    assert cluster_detections([]) == []

def test_two_records_far_apart_kept_separate():
    # 15m apart — should stay as 2 records
    r1 = make_record(3.1390, 101.6869, 0.5)
    r2 = make_record(3.1392, 101.6869, 0.3)  # ~22m north
    result = cluster_detections([r1, r2], radius_m=10)
    assert len(result) == 2

def test_two_records_close_together_merged():
    # same location — should merge to 1
    r1 = make_record(3.1390, 101.6869, 0.5)
    r2 = make_record(3.1390, 101.6869, 0.9)
    result = cluster_detections([r1, r2], radius_m=10)
    assert len(result) == 1

def test_highest_severity_kept():
    r1 = make_record(3.1390, 101.6869, 0.3)
    r2 = make_record(3.1390, 101.6869, 0.9)
    result = cluster_detections([r1, r2], radius_m=10)
    assert result[0]["severity"]["score"] == 0.9