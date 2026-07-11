"""Tests for GPS interpolation will be added with Phase 5."""

from src.geotagging.gps_parser import parse_gps_log
from src.geotagging.interpolator import interpolate_gps

def test_parse_gps_log(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text(
        "timestamp_ms,latitude,longitude,altitude_m,speed_kmh\n"
        "0,3.1390,101.6869,42.0,15.0\n"
        "1000,3.1391,101.6870,42.0,15.0\n"
    )
    df = parse_gps_log(str(csv))
    assert len(df) == 2
    assert "latitude" in df.columns
    assert "longitude" in df.columns

def test_interpolation_midpoint(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text(
        "timestamp_ms,latitude,longitude,altitude_m,speed_kmh\n"
        "0,3.0,101.0,42.0,15.0\n"
        "1000,4.0,102.0,42.0,15.0\n"
    )
    df = parse_gps_log(str(csv))
    lat, lon = interpolate_gps(df, 500)
    assert abs(lat - 3.5) < 0.0001
    assert abs(lon - 101.5) < 0.0001

def test_interpolation_clamps_before_start(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text(
        "timestamp_ms,latitude,longitude,altitude_m,speed_kmh\n"
        "1000,3.0,101.0,42.0,15.0\n"
        "2000,4.0,102.0,42.0,15.0\n"
    )
    df = parse_gps_log(str(csv))
    lat, lon = interpolate_gps(df, 0)  # before log starts
    assert lat == 3.0  # clamped to first point
    assert lon == 101.0

def test_interpolation_clamps_after_end(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text(
        "timestamp_ms,latitude,longitude,altitude_m,speed_kmh\n"
        "0,3.0,101.0,42.0,15.0\n"
        "1000,4.0,102.0,42.0,15.0\n"
    )
    df = parse_gps_log(str(csv))
    lat, lon = interpolate_gps(df, 9999)  # after log ends
    assert lat == 4.0  # clamped to last point