"""Tests for the YOLOv11 B4 run artifact checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_yolov11_run import main, validate_yolov11_run


def test_validate_yolov11_run_accepts_complete_run(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path)

    summary = validate_yolov11_run(run_dir)

    assert summary == {
        "run_dir": str(run_dir),
        "epoch": 50,
        "best_epoch": 50,
        "configured_epochs": 50,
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


def test_validate_yolov11_run_rejects_missing_training_args(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path)
    (run_dir / "args.yaml").unlink()

    with pytest.raises(FileNotFoundError, match="args.yaml"):
        validate_yolov11_run(run_dir)


def test_validate_yolov11_run_rejects_args_without_epochs(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path)
    (run_dir / "args.yaml").write_text("model: yolo11m-seg.pt\n", encoding="utf-8")

    with pytest.raises(ValueError, match="epochs setting"):
        validate_yolov11_run(run_dir)


def test_validate_yolov11_run_rejects_non_finite_training_loss(
    tmp_path: Path,
) -> None:
    run_dir = _write_run_dir(tmp_path)
    (run_dir / "results.csv").write_text(
        (
            _results_header()
            + "12,2.0,nan,3.0,2.0,2.1,1.7,3.1,2.2,"
            "0.1000,0.0500,0.2000,0.3000\n"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"epoch 12.*train/seg_loss.*nan"):
        validate_yolov11_run(run_dir)


def test_validate_yolov11_run_reports_best_finite_epoch(tmp_path: Path) -> None:
    run_dir = _write_run_dir(tmp_path, epoch=20, configured_epochs=50)
    (run_dir / "results.csv").write_text(
        (
            _results_header()
            + "10,2.0,1.7,3.0,2.1,2.1,1.8,3.1,2.2,"
            "0.0496,0.0158,0.2850,0.0715\n"
            + "20,1.9,1.6,2.9,2.0,2.0,1.7,3.0,2.1,"
            "0.0400,0.0100,0.2500,0.0600\n"
        ),
        encoding="utf-8",
    )

    summary = validate_yolov11_run(run_dir)

    assert summary["epoch"] == 20
    assert summary["best_epoch"] == 10
    assert summary["mask_map50"] == 0.0496
    assert summary["mask_map50_95"] == 0.0158


def test_check_yolov11_run_cli_prints_epoch_configuration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = _write_run_dir(tmp_path)

    assert main(["--run-dir", str(run_dir)]) == 0

    output = capsys.readouterr().out
    assert "final_epoch=50 configured_epochs=50 best_epoch=50" in output
    assert "mask_mAP50=0.6123" in output


def _write_run_dir(
    root: Path,
    *,
    epoch: int = 50,
    configured_epochs: int = 50,
) -> Path:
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

    (run_dir / "args.yaml").write_text(
        f"epochs: {configured_epochs}\n",
        encoding="utf-8",
    )

    (run_dir / "results.csv").write_text(
        (
            _results_header()
            + f"{epoch},1.0,0.9,0.8,0.7,1.1,1.0,0.9,0.8,"
            "0.6123,0.4111,0.7200,0.6800\n"
        ),
        encoding="utf-8",
    )
    return run_dir


def _results_header() -> str:
    return (
        "epoch,train/box_loss,train/seg_loss,train/cls_loss,train/dfl_loss,"
        "val/box_loss,val/seg_loss,val/cls_loss,val/dfl_loss,"
        "metrics/mAP50(M),metrics/mAP50-95(M),"
        "metrics/precision(M),metrics/recall(M)\n"
    )
