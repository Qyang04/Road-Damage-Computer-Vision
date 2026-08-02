"""Read  GPS coordinates from an uploaded image's EXIF metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

_TAG_DATETIME_ORIGINAL = 36867
_TAG_DATETIME_DIGITIZED = 36868
_TAG_DATETIME = 306


def extract_image_gps(image_path: str | Path) -> dict[str, Any] | None:

    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception:
        return None

    if not gps_ifd:
        return None

    gps = {ExifTags.GPSTAGS.get(tag, tag): value for tag, value in gps_ifd.items()}
    lat = _dms_to_degrees(gps.get("GPSLatitude"))
    lon = _dms_to_degrees(gps.get("GPSLongitude"))
    if lat is None or lon is None:
        return None

    if gps.get("GPSLatitudeRef") == "S":
        lat = -lat
    if gps.get("GPSLongitudeRef") == "W":
        lon = -lon

    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None  

    altitude_m = _to_float(gps.get("GPSAltitude"))
    if altitude_m is not None and gps.get("GPSAltitudeRef") == 1:
        altitude_m = -altitude_m

    timestamp = (
        exif_ifd.get(_TAG_DATETIME_ORIGINAL)
        or exif_ifd.get(_TAG_DATETIME_DIGITIZED)
        or exif.get(_TAG_DATETIME)
    )

    return {
        "lat": lat,
        "lon": lon,
        "altitude_m": altitude_m,
        "timestamp": timestamp,
    }


def _dms_to_degrees(value: Any) -> float | None:  # noqa: ANN401
    if value is None or len(value) != 3:
        return None
    degrees, minutes, seconds = (float(part) for part in value)
    return degrees + minutes / 60 + seconds / 3600


def _to_float(value: Any) -> float | None:  # noqa: ANN401
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
