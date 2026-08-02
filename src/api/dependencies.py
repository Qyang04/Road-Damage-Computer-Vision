"""Shared API dependencies and model loading."""

from __future__ import annotations

import hashlib
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.models.yolov11.predictor import YOLOv11Predictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
WEIGHTS_ENV_VAR = "ROAD_DAMAGE_WEIGHTS"
DEFAULT_WEIGHTS_GLOBS = (
    "runs/yolov11/*/weights/best.pt",
    "runs/yolov11/*.pt",
)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class ModelUnavailableError(RuntimeError):
    """Raised when no trained weights can be found, or the inference
    dependencies (e.g. ultralytics) aren't installed. Callers must surface
    this to the user as a clear error rather than falling back to fake data.
    """


def _verify_production_weights(
    weights_path: Path,
    config: dict[str, Any],
) -> None:
    """Reject a checkpoint that is not the selected production artifact."""

    expected_sha256 = config.get("yolov11", {}).get("production_weights_sha256")
    if not isinstance(expected_sha256, str) or SHA256_PATTERN.fullmatch(
        expected_sha256
    ) is None:
        raise ModelUnavailableError(
            "yolov11.production_weights_sha256 must be a 64-character "
            "lowercase SHA-256 digest"
        )

    digest = hashlib.sha256()
    with weights_path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    observed_sha256 = digest.hexdigest()
    if observed_sha256 != expected_sha256:
        raise ModelUnavailableError(
            "YOLO production checkpoint SHA-256 mismatch; "
            f"expected {expected_sha256}, observed {observed_sha256}. "
            f"Set {WEIGHTS_ENV_VAR} to the published best.pt file."
        )


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def find_weights_path() -> Path | None:
    """Resolve the trained YOLOv11 weights file to load for inference.

    Checks the ROAD_DAMAGE_WEIGHTS env var first, then falls back to the
    most recently modified match under runs/yolov11/ (either the trainer's
    own <run_name>/weights/best.pt layout, or a weights file placed there
    directly).
    """

    env_path = os.environ.get(WEIGHTS_ENV_VAR)
    if env_path:
        path = Path(env_path)
        return path if path.is_file() else None

    candidates = [
        path
        for pattern in DEFAULT_WEIGHTS_GLOBS
        for path in PROJECT_ROOT.glob(pattern)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


_predictor_lock = threading.Lock()
_predictor: YOLOv11Predictor | None = None


def get_predictor() -> YOLOv11Predictor:
    """Return the shared YOLOv11Predictor, building it on first use."""

    global _predictor
    if _predictor is not None:
        return _predictor

    with _predictor_lock:
        if _predictor is not None:
            return _predictor

        weights_path = find_weights_path()
        if weights_path is None:
            raise ModelUnavailableError(
                "No trained YOLOv11 weights found. Train a model with "
                "scripts/run_training_yolo.sh (produces "
                "runs/yolov11/best.pt), or point the "
                f"{WEIGHTS_ENV_VAR} environment variable at an existing "
                "weights file."
            )

        config = load_config()
        _verify_production_weights(weights_path, config)
        try:
            _predictor = YOLOv11Predictor(weights_path, config)
        except ImportError as exc:
            raise ModelUnavailableError(
                "The 'ultralytics' package is required for inference but "
                "isn't installed. Run: pip install -r requirements.txt"
            ) from exc
        except ValueError as exc:
            raise ModelUnavailableError(
                f"The selected YOLO checkpoint is incompatible: {exc}"
            ) from exc

        return _predictor
