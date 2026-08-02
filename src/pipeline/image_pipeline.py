"""Run the trained model on a single uploaded road image."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2

from src.geotagging.exif_gps import extract_image_gps
from src.pipeline.inference_utils import build_geojson, detection_to_record
from src.pipeline.visualization import render_annotated_image


def run_image_pipeline(
    image_path: str | Path,
    predictor: Any,
    config: dict[str, Any],
    *,
    progress_cb: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    if progress_cb:
        progress_cb(0.05)

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Could not read image file: {image_path}")

    if progress_cb:
        progress_cb(0.2)

    detections = predictor.predict_frame(frame)

    if progress_cb:
        progress_cb(0.8)

    gps = extract_image_gps(image_path)
    if gps:
        lat, lon, captured_at = gps["lat"], gps["lon"], gps["timestamp"]
        print(
            f"[EXIF GPS] {image_path}: lat={lat:.6f}, lon={lon:.6f}, "
            f"altitude_m={gps['altitude_m']}, timestamp={captured_at}"
        )
    else:
        lat, lon, captured_at = None, None, None
        print(f"[EXIF GPS] {image_path}: no GPS metadata found — location unavailable")

    records = [
        detection_to_record(
            det,
            frame_shape=frame.shape[:2],
            frame_id=0,
            timestamp_ms=0.0,
            lat=lat,
            lon=lon,
            captured_at=captured_at,
            config=config,
        )
        for det in detections
    ]

    geojson = build_geojson(records)
    geojson["preview_image"] = render_annotated_image(frame, detections, records)

    if progress_cb:
        progress_cb(1.0)

    return geojson
