"""Pipeline processing routes: trigger real model inference for a job
created by POST /upload/media, and report back its progress/result.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException

from src.api.dependencies import ModelUnavailableError, get_predictor, load_config
from src.api.job_store import job_store
from src.api.routers.detections import results_store
from src.api.schemas import JobStatus
from src.pipeline.image_pipeline import run_image_pipeline

router = APIRouter()

_executor = ThreadPoolExecutor(max_workers=2)


@router.post("/{job_id}", response_model=JobStatus)
def start_processing(job_id: str) -> JobStatus:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job ID not found")
    if job.status == "processing":
        raise HTTPException(status_code=409, detail="Job is already processing")

    job_store.update(job_id, status="processing", progress=0.0, error=None)
    _executor.submit(_run_job, job_id)
    return JobStatus(job_id=job_id, status="processing", progress=0.0)


@router.get("/{job_id}", response_model=JobStatus)
def get_processing_status(job_id: str) -> JobStatus:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return JobStatus(
        job_id=job.job_id, status=job.status, progress=job.progress, error=job.error
    )


def _run_job(job_id: str) -> None:
    job = job_store.get(job_id)
    if job is None:
        return

    def progress_cb(value: float) -> None:
        job_store.update(job_id, progress=round(value, 3))

    try:
        predictor = get_predictor()
        config = load_config()

        geojson = run_image_pipeline(
            job.file_path, predictor, config, progress_cb=progress_cb
        )

        results_store[job_id] = geojson
        job_store.update(job_id, status="done", progress=1.0)
    except ModelUnavailableError as exc:
        job_store.update(job_id, status="failed", error=str(exc))
    except Exception as exc:  # surface to the user instead of crashing the worker
        job_store.update(job_id, status="failed", error=f"Inference failed: {exc}")
