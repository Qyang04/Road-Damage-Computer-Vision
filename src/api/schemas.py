"""Pydantic schemas for the API."""

from pydantic import BaseModel
from typing import Optional

class DetectionRecord(BaseModel):
    id: str
    frame_id: int
    timestamp_ms: float
    lat: float
    lon: float
    class_id: int
    class_name: str
    confidence: float
    mask_area: int
    severity: dict
    bbox: list[float]

class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending" | "processing" | "done" | "failed"
    progress: Optional[float] = None
    error: Optional[str] = None