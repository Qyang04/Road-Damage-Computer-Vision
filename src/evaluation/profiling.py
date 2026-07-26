"""Batch-one inference timing and CUDA memory evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np


class TorchDeviceProbe:
    """Synchronize and profile a selected PyTorch CUDA device when available."""

    def __init__(self, device: str) -> None:
        import torch

        self._torch = torch
        self._device = torch.device(device)
        self._cuda_enabled = self._device.type == "cuda" and torch.cuda.is_available()
        self.device_name = (
            torch.cuda.get_device_name(self._device)
            if self._cuda_enabled
            else str(self._device)
        )

    def synchronize(self) -> None:
        if self._cuda_enabled:
            self._torch.cuda.synchronize(self._device)

    def reset_peak_memory(self) -> None:
        if self._cuda_enabled:
            self._torch.cuda.reset_peak_memory_stats(self._device)

    def peak_memory_mib(self) -> float | None:
        if not self._cuda_enabled:
            return None
        allocated = self._torch.cuda.max_memory_allocated(self._device)
        return round(float(allocated) / (1024**2), 2)


def summarize_inference_times(
    inference_times_s: Sequence[float],
    *,
    warmup_images: int,
    device_name: str,
    peak_vram_mib: float | None,
) -> dict[str, Any]:
    """Summarize synchronized batch-one latency without model-loading time."""

    values = np.asarray(inference_times_s, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("at least one timed inference is required")
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("inference times must be finite and positive")
    mean_seconds = float(values.mean())
    return {
        "warmup_images": int(warmup_images),
        "timed_images": int(values.size),
        "mean_latency_ms": mean_seconds * 1000.0,
        "median_latency_ms": float(np.median(values)) * 1000.0,
        "p95_latency_ms": float(np.percentile(values, 95)) * 1000.0,
        "fps_batch1": 1.0 / mean_seconds,
        "peak_vram_mib": peak_vram_mib,
        "device_name": device_name,
    }


def checkpoint_evidence(path: str | Path) -> dict[str, Any]:
    """Record immutable checkpoint identity without loading it."""

    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(checkpoint),
        "bytes": checkpoint.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def parameter_count(model: Any) -> int | None:
    """Return a best-effort model parameter count."""

    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    total = 0
    try:
        for parameter in parameters():
            total += int(parameter.numel())
    except (AttributeError, TypeError):
        return None
    return total
