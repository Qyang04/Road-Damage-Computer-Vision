"""Tests for evaluation timing and immutable checkpoint evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.evaluation.profiling import (
    TorchDeviceProbe,
    checkpoint_evidence,
    parameter_count,
    summarize_inference_times,
)


class FakeParameter:
    def __init__(self, count: int) -> None:
        self.count = count

    def numel(self) -> int:
        return self.count


class FakeModel:
    def parameters(self):
        return iter((FakeParameter(3), FakeParameter(7)))


def test_checkpoint_and_parameter_evidence(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")

    assert checkpoint_evidence(checkpoint) == {
        "path": str(checkpoint.resolve()),
        "bytes": 10,
        "sha256": hashlib.sha256(b"checkpoint").hexdigest(),
    }
    assert parameter_count(FakeModel()) == 10
    assert parameter_count(object()) is None


def test_checkpoint_evidence_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        checkpoint_evidence(tmp_path / "missing.pth")


@pytest.mark.parametrize("times", [[], [0.0], [float("nan")]])
def test_runtime_summary_rejects_missing_or_invalid_timings(times: list[float]) -> None:
    with pytest.raises(ValueError, match="inference"):
        summarize_inference_times(
            times,
            warmup_images=0,
            device_name="cpu",
            peak_vram_mib=None,
        )


def test_cpu_device_probe_is_safe_without_cuda() -> None:
    probe = TorchDeviceProbe("cpu")

    probe.synchronize()
    probe.reset_peak_memory()

    assert probe.device_name == "cpu"
    assert probe.peak_memory_mib() is None
