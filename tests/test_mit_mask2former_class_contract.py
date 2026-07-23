"""Tests for the dataset-driven MiT-Mask2Former class contract."""

from __future__ import annotations

import pytest

from src.models.mit_mask2former.contracts import class_names_from_config


MEMBER_DATASET_CLASSES = (
    "Pothole",
    "Manhole",
    "Alligator Crack",
    "Patch",
)


def test_class_names_follow_contiguous_project_config() -> None:
    config = {
        "classes": {
            index: name for index, name in enumerate(MEMBER_DATASET_CLASSES)
        }
    }

    assert class_names_from_config(config) == MEMBER_DATASET_CLASSES


@pytest.mark.parametrize(
    ("classes", "message"),
    [
        ({1: "Pothole"}, "contiguous"),
        ({0: "Pothole", 2: "Patch"}, "contiguous"),
        ({0: "Pothole", 1: "Pothole"}, "unique"),
        ({0: "Pothole", 1: "  "}, "non-empty"),
        ({"0": "Pothole"}, "integer"),
    ],
)
def test_class_names_reject_ambiguous_project_config(
    classes: dict[object, str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        class_names_from_config({"classes": classes})
