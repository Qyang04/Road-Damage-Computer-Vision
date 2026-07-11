"""Video and GPS upload endpoints."""

import uuid
from fastapi import APIRouter, UploadFile, File

router = APIRouter()

# In-memory job store (good enough for this project)
jobs = {}

@router.post("/video")
async def upload_video(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "pending", "filename": file.filename}
    return {"job_id": job_id, "status": "pending"}

@router.post("/gps")
async def upload_gps(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "pending", "filename": file.filename}
    return {"job_id": job_id, "status": "pending"}