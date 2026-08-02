"""Thread-safe job tracking shared by the upload/process/detections
routers. One job = one uploaded image working through the real inference
pipeline (see src/pipeline/image_pipeline.py)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from src.api import persistence


@dataclass
class Job:
    job_id: str
    media_type: str  # "image"
    filename: str
    file_path: str
    size_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "uploaded" 
    progress: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.time)


class JobStore:

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        for row in persistence.load_jobs():
            job = Job(**row)
            self._jobs[job.job_id] = job

    def create(
        self,
        *,
        job_id: str,
        media_type: str,
        filename: str,
        file_path: str,
        size_bytes: int,
        metadata: dict[str, Any],
    ) -> Job:
        job = Job(
            job_id=job_id,
            media_type=media_type,
            filename=filename,
            file_path=file_path,
            size_bytes=size_bytes,
            metadata=metadata,
        )
        with self._lock:
            self._jobs[job_id] = job
        persistence.save_job(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in fields.items():
                setattr(job, key, value)
        persistence.save_job(job)

    def list_all(self) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
        persistence.delete_job(job_id)


job_store = JobStore()
