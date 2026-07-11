"""Detection results endpoints."""

from fastapi import APIRouter, HTTPException

router = APIRouter()

# Shared in-memory results store
results_store = {}

@router.get("/{job_id}")
def get_detections(job_id: str):
    if job_id not in results_store:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return results_store[job_id]

@router.get("/{job_id}/summary")
def get_summary(job_id: str):
    if job_id not in results_store:
        raise HTTPException(status_code=404, detail="Job ID not found")
    geojson = results_store[job_id]
    total = len(geojson.get("features", []))
    return {"job_id": job_id, "total_detections": total}