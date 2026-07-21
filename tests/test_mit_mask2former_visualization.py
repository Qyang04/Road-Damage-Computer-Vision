"""Regression tests for the MiT-Mask2Former GT visualization adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest  # type: ignore[reportMissingImports]
import torch

from src.models.mit_mask2former.dataset_gate import (
    _prepare_visualization_sample,
)


class FakeHorizontalBoxes:
    """Box wrapper that reproduces MMDetection's missing ``sum`` method."""


class FakeDataSample:
    def __init__(self, bboxes: object) -> None:
        self.gt_instances = SimpleNamespace(bboxes=bboxes)

    def cpu(self) -> FakeDataSample:
        return FakeDataSample(self.gt_instances.bboxes)


def test_visualization_adapter_converts_box_wrapper_on_cpu_copy() -> None:
    boxes = FakeHorizontalBoxes()
    sample = FakeDataSample(boxes)

    with pytest.raises(AttributeError):
        sample.gt_instances.bboxes.sum()

    def convert_box_types(samples: list[Any]) -> list[Any]:
        samples[0].gt_instances.bboxes = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        return samples

    prepared = _prepare_visualization_sample(sample, convert_box_types)

    assert prepared is not sample
    assert sample.gt_instances.bboxes is boxes
    assert prepared.gt_instances.bboxes.sum().item() == 10.0
