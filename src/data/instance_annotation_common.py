"""Shared, dependency-light helpers for the human instance-annotation pilot."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import cv2  # type: ignore[reportMissingImports]
import numpy as np
from pycocotools import mask as mask_utils  # type: ignore[reportMissingImports]


DirectoryBuilder = Callable[[Path], dict[str, Any]]
OVERLAY_COLORS = (
    (46, 204, 113),
    (52, 152, 219),
    (241, 196, 15),
    (231, 76, 60),
)


def publish_new_directory(
    output_dir: str | Path,
    *,
    build_staging: DirectoryBuilder,
) -> dict[str, Any]:
    """Build an artifact atomically and refuse every overwrite."""

    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"output directory already exists; choose a new path: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        result = build_staging(staging)
        staging.rename(destination)
        return result
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def load_json_object(path: str | Path, *, label: str) -> dict[str, Any]:
    """Load a JSON object with a boundary-specific error."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"{label} does not exist: {source}")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {source}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be a JSON object")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write stable, finite JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of one file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_hashes(root: Path, *, excluded_names: set[str]) -> dict[str, str]:
    """Hash every published file except explicitly self-describing artifacts."""

    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in excluded_names
    }


def read_image(path: Path) -> np.ndarray:
    """Decode one image without relying on platform-specific path handling."""

    if not path.is_file():
        raise FileNotFoundError(f"image does not exist: {path}")
    payload = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"image is not decodable: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> str:
    """Encode one PNG and return the byte-level SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded, buffer = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not encoded:
        raise OSError(f"failed to encode PNG: {path}")
    payload = buffer.tobytes()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def decode_coco_segmentation(
    segmentation: Any,
    *,
    height: int,
    width: int,
) -> np.ndarray:
    """Decode polygon or RLE COCO segmentation into a boolean mask."""

    try:
        if isinstance(segmentation, list):
            _validate_polygon_list(segmentation)
            rles = mask_utils.frPyObjects(segmentation, height, width)
            encoded = mask_utils.merge(rles)
        elif isinstance(segmentation, dict):
            counts = segmentation.get("counts")
            size = segmentation.get("size")
            if (
                not isinstance(size, list)
                or size != [height, width]
                or not isinstance(counts, (list, str))
            ):
                raise ValueError("RLE segmentation has invalid size or counts")
            encoded = (
                mask_utils.frPyObjects(segmentation, height, width)
                if isinstance(counts, list)
                else segmentation
            )
        else:
            raise ValueError("segmentation must be polygons or COCO RLE")
        decoded = mask_utils.decode(cast(Any, encoded))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"segmentation cannot be decoded: {exc}") from exc
    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)
    mask = np.asarray(decoded, dtype=bool)
    if mask.shape != (height, width) or not np.any(mask):
        raise ValueError("segmentation decodes to an empty or wrong-sized mask")
    return mask


def render_mask_comparison(
    image: np.ndarray,
    masks: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    heading: str,
) -> np.ndarray:
    """Render original and mask overlay side by side without changing inputs."""

    if len(masks) != len(labels):
        raise ValueError("mask and label counts differ")
    overlay = image.copy()
    for index, (mask, label) in enumerate(zip(masks, labels)):
        if mask.shape != image.shape[:2]:
            raise ValueError("overlay mask dimensions differ from the image")
        color = OVERLAY_COLORS[index % len(OVERLAY_COLORS)]
        color_layer = np.zeros_like(overlay)
        color_layer[mask] = color
        overlay = np.where(
            mask[..., None],
            cv2.addWeighted(overlay, 0.55, color_layer, 0.45, 0),
            overlay,
        )
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, contours, -1, color, 2)
        _put_text(overlay, label, 22 + index * 24, color)
    _put_text(overlay, heading, 22 + len(labels) * 24, (255, 255, 255))
    return np.concatenate((image, overlay), axis=1)


def is_rectangle_like_mask(mask: np.ndarray, *, threshold: float = 0.98) -> bool:
    """Return whether a mask almost completely fills its tight bounding box."""

    rows, columns = np.where(mask)
    if not len(rows):
        return False
    height = int(rows.max() - rows.min() + 1)
    width = int(columns.max() - columns.min() + 1)
    return float(mask.sum()) / float(height * width) >= threshold


def _validate_polygon_list(segmentation: list[Any]) -> None:
    if not segmentation:
        raise ValueError("polygon segmentation is empty")
    for polygon in segmentation:
        if (
            not isinstance(polygon, list)
            or len(polygon) < 6
            or len(polygon) % 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                for value in polygon
            )
        ):
            raise ValueError("polygon segmentation contains invalid coordinates")


def _put_text(
    image: np.ndarray,
    text: str,
    y: int,
    color: tuple[int, int, int],
) -> None:
    cv2.putText(
        image,
        text[:120],
        (8, min(max(y, 18), image.shape[0] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text[:120],
        (8, min(max(y, 18), image.shape[0] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )
