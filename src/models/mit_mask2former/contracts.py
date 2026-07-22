"""Validated contracts shared by the plain MiT-B0 Mask2Former baseline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MIT_B0_OUTPUT_CHANNELS = (32, 64, 160, 256)
MIT_OUTPUT_STRIDES = (4, 8, 16, 32)
ROAD_DAMAGE_CLASSES = (
    "D00",
    "D01",
    "D0w0",
    "D10",
    "D11",
    "D20",
    "D40",
    "D43",
    "D44",
    "D50",
)
ROAD_DAMAGE_NUM_THINGS_CLASSES = len(ROAD_DAMAGE_CLASSES)
MASK2FORMER_NUM_QUERIES = 100


def class_names_from_config(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the validated contiguous class order declared by ``config.yaml``."""

    classes = config.get("classes")
    if not isinstance(classes, Mapping) or not classes:
        raise ValueError("config.classes must be a non-empty mapping")

    indexed: list[tuple[int, str]] = []
    for class_id, class_name in classes.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError("config.classes keys must be integer class IDs")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError("config.classes names must be non-empty strings")
        indexed.append((class_id, class_name.strip()))

    indexed.sort(key=lambda item: item[0])
    observed_ids = [class_id for class_id, _ in indexed]
    if observed_ids != list(range(len(indexed))):
        raise ValueError(
            "config.classes IDs must be contiguous and start at zero"
        )

    class_names = tuple(class_name for _, class_name in indexed)
    if len(set(class_names)) != len(class_names):
        raise ValueError("config.classes names must be unique")
    return class_names
