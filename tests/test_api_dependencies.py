"""Tests for deterministic production-model loading."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.api import dependencies


def _config(expected_sha256: str) -> dict:
    return {
        "classes": {0: "Cracks", 1: "Potholes"},
        "yolov11": {
            "conf_threshold": 0.25,
            "iou_threshold": 0.5,
            "production_weights_sha256": expected_sha256,
        },
    }


@pytest.fixture(autouse=True)
def reset_cached_predictor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dependencies, "_predictor", None)
    yield
    monkeypatch.setattr(dependencies, "_predictor", None)


def test_get_predictor_rejects_checkpoint_with_wrong_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights_path = tmp_path / "best.pt"
    weights_path.write_bytes(b"wrong checkpoint")
    predictor_calls: list[tuple[Path, dict]] = []

    monkeypatch.setattr(dependencies, "find_weights_path", lambda: weights_path)
    monkeypatch.setattr(dependencies, "load_config", lambda: _config("0" * 64))
    monkeypatch.setattr(
        dependencies,
        "YOLOv11Predictor",
        lambda path, config: predictor_calls.append((path, config)),
    )

    with pytest.raises(dependencies.ModelUnavailableError, match="SHA-256 mismatch"):
        dependencies.get_predictor()

    assert predictor_calls == []


def test_get_predictor_accepts_checkpoint_with_approved_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_bytes = b"approved checkpoint"
    weights_path = tmp_path / "best.pt"
    weights_path.write_bytes(checkpoint_bytes)
    expected_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    sentinel = object()

    monkeypatch.setattr(dependencies, "find_weights_path", lambda: weights_path)
    monkeypatch.setattr(
        dependencies,
        "load_config",
        lambda: _config(expected_sha256),
    )
    monkeypatch.setattr(
        dependencies,
        "YOLOv11Predictor",
        lambda path, config: sentinel,
    )

    assert dependencies.get_predictor() is sentinel
