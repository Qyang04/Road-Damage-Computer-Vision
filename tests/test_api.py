"""Tests for the API will be added with Phase 7."""

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_upload_video_returns_job_id():
    response = client.post(
        "/upload/video",
        files={"file": ("test.mp4", b"fake video content", "video/mp4")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "pending"

def test_upload_gps_returns_job_id():
    response = client.post(
        "/upload/gps",
        files={"file": ("test.csv", b"timestamp_ms,latitude,longitude\n0,3.139,101.686", "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "pending"

def test_detections_unknown_job_id_returns_404():
    response = client.get("/detections/nonexistent-job-id")
    assert response.status_code == 404

def test_detections_summary_unknown_job_id_returns_404():
    response = client.get("/detections/nonexistent-job-id/summary")
    assert response.status_code == 404