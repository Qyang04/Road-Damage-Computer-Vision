"""Tests for Track A preprocessing (blur detection, letterbox, normalisation)."""

from __future__ import annotations

import cv2
import numpy as np

from src.data.preprocessor import is_blurry, letterbox_resize, normalise


def _textured_frame(h: int = 480, w: int = 640, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_is_blurry_true_on_synthetic_blurry_frame() -> None:
    sharp = _textured_frame()
    blurry = cv2.GaussianBlur(sharp, (31, 31), 15)
    assert is_blurry(blurry, threshold=100)


def test_is_blurry_false_on_sharp_frame() -> None:
    assert not is_blurry(_textured_frame(), threshold=100)


def test_letterbox_resize_always_outputs_target_square() -> None:
    for h, w in [(480, 640), (640, 480), (1080, 1920), (640, 640), (100, 900)]:
        out = letterbox_resize(_textured_frame(h, w), target=640)
        assert out.shape == (640, 640, 3)
        assert out.dtype == np.uint8


def test_letterbox_resize_pads_with_grey_and_preserves_aspect() -> None:
    frame = np.full((320, 640, 3), 200, dtype=np.uint8)
    out = letterbox_resize(frame, target=640)
    # Content scales 2x to 640x640 wide, 640 tall -> pad 160 top and bottom.
    assert (out[0] == 114).all() and (out[-1] == 114).all()
    assert (out[320] == 200).all()


def test_normalise_output_mean_near_zero() -> None:
    # A frame whose channel means equal the ImageNet means normalises to ~0.
    mean_bgr = (np.array([0.406, 0.456, 0.485]) * 255).astype(np.uint8)
    frame = np.tile(mean_bgr, (64, 64, 1))
    out = normalise(frame)
    assert out.dtype == np.float32 or out.dtype == np.float64
    assert abs(float(out.mean())) < 0.05
