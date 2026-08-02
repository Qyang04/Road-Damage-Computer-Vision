"""Deterministic per-instance colour for segmentation visualization."""

from __future__ import annotations

import colorsys

SATURATION = 0.75
VALUE = 0.95


def instance_hue(instance_id: str) -> int:

    h = 0
    for ch in instance_id:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h % 360


def instance_color_bgr(instance_id: str) -> tuple[int, int, int]:
    """OpenCV-ready (B, G, R) 0-255 colour for a detection id."""

    r, g, b = colorsys.hsv_to_rgb(instance_hue(instance_id) / 360.0, SATURATION, VALUE)
    return (round(b * 255), round(g * 255), round(r * 255))
