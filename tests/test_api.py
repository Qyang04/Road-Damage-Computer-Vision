"""Tests for the API will be added with Phase 7."""

import io
import shutil
import uuid
from pathlib import Path

import cv2
import pillow_heif
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import persistence
from src.api.job_store import job_store
from src.api.main import app
from src.api.routers.detections import results_store

client = TestClient(app)

_FAKE_GEOJSON = {"type": "FeatureCollection", "features": [], "preview_image": None}


def _make_done_job(job_id: str, filename: str) -> None:
    """A job + result pair good enough to exercise the history/delete
    endpoints without running real inference."""
    job_store.create(
        job_id=job_id, media_type="image", filename=filename,
        file_path=f"outputs/uploads/{job_id}/{filename}", size_bytes=1, metadata={},
    )
    job_store.update(job_id, status="done", progress=1.0)
    results_store[job_id] = _FAKE_GEOJSON


def _cleanup_job(job_id: str) -> None:
    results_store.pop(job_id, None)
    job_store.delete(job_id)


def _build_heic_bytes() -> bytes:
    """A minimal synthetic HEIC with GPS + capture-time EXIF, standing in
    for a real iPhone photo — exercises the same Pillow/pillow-heif decode
    path a genuine IMG_xxxx.HEIC upload would.
    """
    exif = Image.Exif()
    exif[34853] = {1: "N", 2: (3.0, 7.0, 4.8), 3: "E", 4: (101.0, 36.0, 57.6)}  # GPSInfo
    exif[34665] = {36867: "2026:08:01 12:25:11"}  # Exif IFD: DateTimeOriginal

    heif_file = pillow_heif.from_pillow(Image.new("RGB", (800, 600), (120, 140, 160)))
    buf = io.BytesIO()
    heif_file.save(buf, format="HEIF", quality=90, exif=exif.tobytes())
    return buf.getvalue()

def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_upload_media_rejects_video_file():
    response = client.post(
        "/upload/media",
        files={"file": ("test.mp4", b"fake video content", "video/mp4")},
    )
    assert response.status_code == 400
    assert ".mp4" in response.json()["detail"]

def test_upload_media_heic_converts_to_jpeg_and_keeps_original_filename():
    heic_bytes = _build_heic_bytes()
    response = client.post(
        "/upload/media",
        files={"file": ("IMG_4436.HEIC", heic_bytes, "image/heic")},
    )
    assert response.status_code == 200
    data = response.json()

    # The name the user actually uploaded is what the API reports back...
    assert data["filename"] == "IMG_4436.HEIC"
    assert data["metadata"]["width"] == 800
    assert data["metadata"]["height"] == 600
    # ...and EXIF GPS/capture-time survive the HEIC -> JPEG round trip.
    assert data["metadata"]["gps"]["lat"] == pytest.approx(3.118, abs=1e-3)
    assert data["metadata"]["gps"]["lon"] == pytest.approx(101.616, abs=1e-3)
    assert data["metadata"]["gps"]["timestamp"] == "2026:08:01 12:25:11"

    # ...while everything downstream (job.file_path, and therefore
    # image_pipeline.py's cv2.imread) is pointed at a converted JPEG, since
    # cv2 has no HEIC codec and would fail on the original file.
    job = job_store.get(data["job_id"])
    try:
        assert job.filename == "IMG_4436.HEIC"
        assert Path(job.file_path).suffix == ".jpg"
        assert cv2.imread(job.file_path) is not None
        assert (Path(job.file_path).parent / "IMG_4436.HEIC").exists()
    finally:
        shutil.rmtree(Path(job.file_path).parent, ignore_errors=True)
        job_store.delete(job.job_id)  # also clears it from the persisted DB


def test_persistence_survives_a_fresh_load():
    """Simulates a backend restart: data saved through persistence.py must
    be readable back by a brand new load, not just from the in-memory dict
    that already has it."""
    job_id = f"test-persistence-{uuid.uuid4()}"
    try:
        job_store.create(
            job_id=job_id, media_type="image", filename="road.jpg",
            file_path=f"outputs/uploads/{job_id}/road.jpg", size_bytes=123,
            metadata={"width": 640, "height": 480},
        )
        job_store.update(job_id, status="done", progress=1.0)
        persistence.save_result(job_id, _FAKE_GEOJSON)

        reloaded_jobs = {row["job_id"]: row for row in persistence.load_jobs()}
        assert job_id in reloaded_jobs
        assert reloaded_jobs[job_id]["filename"] == "road.jpg"
        assert reloaded_jobs[job_id]["status"] == "done"
        assert reloaded_jobs[job_id]["metadata"] == {"width": 640, "height": 480}

        reloaded_results = persistence.load_results()
        assert reloaded_results[job_id] == _FAKE_GEOJSON
    finally:
        persistence.delete_job(job_id)
        results_store.pop(job_id, None)
        job_store.delete(job_id)


def test_detections_history_lists_completed_jobs_newest_first():
    older_id, newer_id = f"test-hist-a-{uuid.uuid4()}", f"test-hist-b-{uuid.uuid4()}"
    try:
        _make_done_job(older_id, "older.jpg")
        job_store.update(older_id, created_at=1000.0)
        persistence.save_job(job_store.get(older_id))

        _make_done_job(newer_id, "newer.jpg")
        job_store.update(newer_id, created_at=2000.0)
        persistence.save_job(job_store.get(newer_id))

        response = client.get("/detections")
        assert response.status_code == 200
        job_ids = [row["job_id"] for row in response.json()]
        assert job_ids.index(newer_id) < job_ids.index(older_id)
    finally:
        _cleanup_job(older_id)
        _cleanup_job(newer_id)


def test_delete_history_removes_job_and_result():
    job_id = f"test-delete-{uuid.uuid4()}"
    _make_done_job(job_id, "to_delete.jpg")

    response = client.delete(f"/detections/{job_id}")
    assert response.status_code == 200
    assert response.json() == {"job_id": job_id, "deleted": True}

    assert client.get(f"/detections/{job_id}").status_code == 404
    assert job_store.get(job_id) is None
    assert job_id not in persistence.load_results()


def test_delete_history_unknown_job_id_returns_404():
    response = client.delete("/detections/nonexistent-job-id")
    assert response.status_code == 404


def test_detections_unknown_job_id_returns_404():
    response = client.get("/detections/nonexistent-job-id")
    assert response.status_code == 404

def test_detections_summary_unknown_job_id_returns_404():
    response = client.get("/detections/nonexistent-job-id/summary")
    assert response.status_code == 404