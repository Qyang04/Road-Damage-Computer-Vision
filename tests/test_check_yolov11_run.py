"""Tests for the YOLOv11 B4 run artifact checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_yolov11_run import validate_yolov11_run


def test_validate_yolov11_run_accepts_complete_run(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path)

    summary = validate_yolov11_run(run_dir)

    assert summary == {
        "run_dir": str(run_dir),
        "epoch": 50,
        "mask_map50": 0.6123,
        "mask_map50_95": 0.4111,
        "mask_precision": 0.72,
        "mask_recall": 0.68,
    }


def test_validate_yolov11_run_rejects_missing_best_weights(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path)
    (run_dir / "weights" / "best.pt").unlink()

    with pytest.raises(FileNotFoundError, match="best.pt"):
        validate_yolov11_run(run_dir)


def test_validate_yolov11_run_rejects_missing_mask_metric_column(
    tmp_path: Path,
) -> None:
    run_dir = _write_run_dir(tmp_path)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B)\n50,0.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metrics/mAP50"):
        validate_yolov11_run(run_dir)


def _write_run_dir(root: Path) -> Path:
    run_dir = root / "road_damage_seg"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True)
    for relative_path in (
        "weights/best.pt",
        "weights/last.pt",
        "results.png",
        "MaskPR_curve.png",
    ):
        (run_dir / relative_path).write_bytes(b"artifact")

    (run_dir / "results.csv").write_text(
        (
            "epoch,metrics/mAP50(M),metrics/mAP50-95(M),"
            "metrics/precision(M),metrics/recall(M)\n"
            "49,0.5000,0.3000,0.6000,0.5500\n"
            "50,0.6123,0.4111,0.7200,0.6800\n"
        ),
        encoding="utf-8",
    )
    return run_dir
