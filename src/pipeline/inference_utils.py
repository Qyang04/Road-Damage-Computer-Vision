"""Turn raw model DetectionResults into API/GeoJSON records."""

from __future__ import annotations

import uuid
from typing import Any

import cv2
import numpy as np

from src.geotagging.severity import compute_severity
from src.pipeline.schemas import DetectionResult

# Cap on simplified polygon vertices per mask contour — keeps the GeoJSON
# payload small without visibly changing the outline (see _mask_polygons).
_CONTOUR_SIMPLIFY_FACTOR = 0.002


def _mask_polygons(mask: np.ndarray) -> list[list[list[float]]]:

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for contour in contours:
        if cv2.contourArea(contour) < 4:
            continue
        epsilon = _CONTOUR_SIMPLIFY_FACTOR * cv2.arcLength(contour, True)
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        points = simplified.reshape(-1, 2).tolist()
        if len(points) >= 3:
            polygons.append(points)
    return polygons


def detection_to_record(
    detection: DetectionResult,
    *,
    frame_shape: tuple[int, int],
    frame_id: int,
    timestamp_ms: float,
    lat: float | None,
    lon: float | None,
    config: dict[str, Any],
    captured_at: str | None = None,
) -> dict[str, Any]:
    geo_cfg = config["geotagging"]
    severity = compute_severity(
        detection.mask_area,
        detection.confidence,
        frame_shape,
        scale_factor=geo_cfg["severity_scale_factor"],
        low_threshold=geo_cfg["severity_low_threshold"],
        high_threshold=geo_cfg["severity_high_threshold"],
    )
    return {
        "id": str(uuid.uuid4()),
        "frame_id": frame_id,
        "timestamp_ms": timestamp_ms,
        "captured_at": captured_at,
        "lat": lat,
        "lon": lon,
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "confidence": detection.confidence,
        "mask_area": detection.mask_area,
        "severity": severity,
        "bbox": list(detection.bbox),
        "mask_polygon": _mask_polygons(detection.mask),
    }


def build_geojson(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a FeatureCollection. Records without real coordinates get a null
    geometry and `location_available: false` rather than a fabricated point.
    """

    features = []
    for record in records:
        lat, lon = record.get("lat"), record.get("lon")
        location_available = lat is not None and lon is not None
        geometry = (
            {"type": "Point", "coordinates": [lon, lat]}
            if location_available
            else None
        )
        properties = {k: v for k, v in record.items() if k not in ("lat", "lon")}
        properties["location_available"] = location_available
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})

    return {"type": "FeatureCollection", "features": features}
