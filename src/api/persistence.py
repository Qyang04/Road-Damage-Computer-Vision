"""SQLite-backed persistence for job + detection history."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

DB_PATH = Path("outputs/app_state.db")
_write_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with _write_lock, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                media_type TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                metadata TEXT NOT NULL,
                status TEXT NOT NULL,
                progress REAL NOT NULL,
                error TEXT,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS results (
                job_id TEXT PRIMARY KEY REFERENCES jobs(job_id),
                geojson TEXT NOT NULL
            )
            """
        )


def save_job(job: Any) -> None:
    """Upserts one Job dataclass instance (duck-typed: any object with the
    same field names works, so this doesn't need to import job_store.Job
    and risk a circular import)."""
    with _write_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO jobs (job_id, media_type, filename, file_path, size_bytes,
                               metadata, status, progress, error, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                media_type=excluded.media_type, filename=excluded.filename,
                file_path=excluded.file_path, size_bytes=excluded.size_bytes,
                metadata=excluded.metadata, status=excluded.status,
                progress=excluded.progress, error=excluded.error,
                created_at=excluded.created_at
            """,
            (
                job.job_id, job.media_type, job.filename, job.file_path,
                job.size_bytes, json.dumps(job.metadata), job.status,
                job.progress, job.error, job.created_at,
            ),
        )


def load_jobs() -> list[dict[str, Any]]:
    if not DB_PATH.exists():
        return []
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM jobs").fetchall()
    jobs = []
    for row in rows:
        d = dict(row)
        d["metadata"] = json.loads(d["metadata"])
        jobs.append(d)
    return jobs


def save_result(job_id: str, geojson: dict[str, Any]) -> None:
    with _write_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO results (job_id, geojson) VALUES (?, ?)
            ON CONFLICT(job_id) DO UPDATE SET geojson=excluded.geojson
            """,
            (job_id, json.dumps(geojson)),
        )


def load_results() -> dict[str, dict[str, Any]]:
    if not DB_PATH.exists():
        return {}
    with _connect() as conn:
        rows = conn.execute("SELECT job_id, geojson FROM results").fetchall()
    return {job_id: json.loads(geojson) for job_id, geojson in rows}


def delete_job(job_id: str) -> None:
    with _write_lock, _connect() as conn:
        conn.execute("DELETE FROM results WHERE job_id = ?", (job_id,))
        conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))


init_db()
