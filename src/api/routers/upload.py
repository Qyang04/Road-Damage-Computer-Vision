"""Single image upload for the Upload Image dashboard feature
(POST /upload/media).
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pillow_heif
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from src.api.dependencies import load_config
from src.api.job_store import job_store
from src.geotagging.exif_gps import extract_image_gps

pillow_heif.register_heif_opener()

router = APIRouter()

HEIF_EXTENSIONS = {".heic", ".heif"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"} | HEIF_EXTENSIONS
UPLOAD_ROOT = Path("outputs/uploads")
CHUNK_SIZE = 1024 * 1024


def _convert_heif_to_jpeg(src_path: Path) -> Path:
    dest_path = src_path.with_suffix(".jpg")
    with Image.open(src_path) as img:
        exif_bytes = img.info.get("exif")
        rgb = img.convert("RGB")
        save_kwargs = {"quality": 95}
        if exif_bytes:
            save_kwargs["exif"] = exif_bytes
        rgb.save(dest_path, "JPEG", **save_kwargs)
    return dest_path


@router.post("/media")
async def upload_media(file: UploadFile = File(...)):
    """Upload a single road image for on-demand inference."""

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file was provided.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix or file.filename}'. "
            f"Allowed formats: {allowed}.",
        )
    media_type = "image"

    config = load_config()
    max_bytes = config["api"]["max_upload_size_mb"] * 1024 * 1024

    job_id = str(uuid.uuid4())
    job_dir = UPLOAD_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest_path = job_dir / safe_name

    size_bytes = 0
    try:
        with dest_path.open("wb") as out_file:
            while chunk := await file.read(CHUNK_SIZE):
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "File exceeds the "
                            f"{config['api']['max_upload_size_mb']} MB upload limit."
                        ),
                    )
                out_file.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    finally:
        await file.close()

    process_path = dest_path
    metadata: dict = {}
    try:
        if suffix in HEIF_EXTENSIONS:
            process_path = _convert_heif_to_jpeg(dest_path)
        with Image.open(process_path) as img:
            metadata["width"], metadata["height"] = img.size
        gps = extract_image_gps(process_path)
        if gps:
            metadata["gps"] = gps
            print(
                f"[EXIF GPS] {safe_name}: lat={gps['lat']:.6f}, lon={gps['lon']:.6f}, "
                f"altitude_m={gps['altitude_m']}, timestamp={gps['timestamp']}"
            )
        else:
            print(f"[EXIF GPS] {safe_name}: no GPS metadata found in EXIF")
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400, detail=f"Could not read the uploaded file: {exc}"
        ) from exc

    job_store.create(
        job_id=job_id,
        media_type=media_type,
        filename=safe_name,
        file_path=str(process_path),
        size_bytes=size_bytes,
        metadata=metadata,
    )

    return {
        "job_id": job_id,
        "media_type": media_type,
        "filename": safe_name,
        "size_bytes": size_bytes,
        "metadata": metadata,
    }
