"""Detection results endpoints."""

import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException

from src.api import persistence
from src.api.job_store import job_store

router = APIRouter()


class ResultsStore(dict):

    def __setitem__(self, job_id, geojson):
        super().__setitem__(job_id, geojson)
        persistence.save_result(job_id, geojson)


results_store = ResultsStore()
results_store.update(persistence.load_results())


@router.get("")
def list_history():
    jobs = [j for j in job_store.list_all() if j.status == "done" and j.job_id in results_store]
    return [
        {"job_id": j.job_id, "filename": j.filename, "geojson": results_store[j.job_id]}
        for j in jobs
    ]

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


@router.delete("/{job_id}")
def delete_history(job_id: str):
    job = job_store.get(job_id)
    if job is None and job_id not in results_store:
        raise HTTPException(status_code=404, detail="Job ID not found")

    results_store.pop(job_id, None)
    job_store.delete(job_id)
    persistence.delete_job(job_id)
    if job is not None:
        shutil.rmtree(Path(job.file_path).parent, ignore_errors=True)
    return {"job_id": job_id, "deleted": True}
