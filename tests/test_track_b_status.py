"""Tests for the Track B progress status reporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.track_b_status import collect_track_b_status, main


def test_collect_track_b_status_reports_pending_empty_workspace(
    tmp_path: Path,
) -> None:
    for split in ("train", "val", "test"):
        image_dir = tmp_path / "splits" / split / "images"
        image_dir.mkdir(parents=True)
        (image_dir / ".gitkeep").write_text("", encoding="utf-8")

    status = collect_track_b_status(
        splits_dir=tmp_path / "splits",
        dataset_yaml=tmp_path / "splits" / "dataset.yaml",
        run_dir=tmp_path / "runs" / "road_damage_seg",
        spot_check_dir=tmp_path / "outputs" / "spot_check",
    )

    assert status["cp1_coco_splits"]["status"] == "pending"
    assert status["b1_yolo_dataset"]["status"] == "pending"
    assert status["b4_training_run"]["status"] == "pending"
    assert status["b5_spot_check"]["status"] == "pending"
    assert status["cp1_coco_splits"]["counts"] == {
        "train": 0,
        "val": 0,
        "test": 0,
    }


def test_collect_track_b_status_reports_ready_gates_and_stub_run(
    tmp_path: Path,
) -> None:
    splits_dir = tmp_path / "splits"
    _write_yolo_dataset(splits_dir)
    run_dir = _write_run_dir(
        tmp_path / "runs",
        epoch=3,
        configured_epochs=3,
    )
    spot_check_dir = tmp_path / "outputs" / "spot_check"
    spot_check_dir.mkdir(parents=True)
    (spot_check_dir / "sample_spot_check.jpg").write_bytes(b"preview")
    (spot_check_dir / "summary.json").write_text(
        json.dumps([{"image": "sample.jpg"}]),
        encoding="utf-8",
    )

    status = collect_track_b_status(
        splits_dir=splits_dir,
        dataset_yaml=splits_dir / "dataset.yaml",
        run_dir=run_dir,
        spot_check_dir=spot_check_dir,
    )

    assert status["cp1_coco_splits"]["status"] == "ready"
    assert status["b1_yolo_dataset"]["status"] == "ready"
    assert status["b4_training_run"]["status"] == "stub_or_incomplete"
    assert "configured for 3 epochs" in status["b4_training_run"]["message"]
    assert status["b5_spot_check"]["status"] == "ready"


def test_collect_track_b_status_flags_early_stopped_real_run_for_review(
    tmp_path: Path,
) -> None:
    run_dir = _write_run_dir(
        tmp_path / "runs",
        epoch=27,
        configured_epochs=50,
    )

    status = collect_track_b_status(
        splits_dir=tmp_path / "splits",
        dataset_yaml=tmp_path / "splits" / "dataset.yaml",
        run_dir=run_dir,
        spot_check_dir=tmp_path / "outputs" / "spot_check",
    )

    training_status = status["b4_training_run"]
    assert training_status["status"] == "review_early_stop"
    assert "ended at epoch 27" in training_status["message"]
    assert "verify early stopping" in training_status["message"]


def test_collect_track_b_status_reports_completed_real_run_ready(
    tmp_path: Path,
) -> None:
    run_dir = _write_run_dir(
        tmp_path / "runs",
        epoch=50,
        configured_epochs=50,
    )

    status = collect_track_b_status(
        splits_dir=tmp_path / "splits",
        dataset_yaml=tmp_path / "splits" / "dataset.yaml",
        run_dir=run_dir,
        spot_check_dir=tmp_path / "outputs" / "spot_check",
    )

    training_status = status["b4_training_run"]
    assert training_status["status"] == "ready"
    assert "all 50 epochs" in training_status["message"]


def test_collect_track_b_status_reports_non_finite_run_invalid(
    tmp_path: Path,
) -> None:
    run_dir = _write_run_dir(
        tmp_path / "runs",
        epoch=20,
        configured_epochs=50,
    )
    results_path = run_dir / "results.csv"
    results_path.write_text(
        results_path.read_text(encoding="utf-8").replace("1.0,0.9", "1.0,nan"),
        encoding="utf-8",
    )

    status = collect_track_b_status(
        splits_dir=tmp_path / "splits",
        dataset_yaml=tmp_path / "splits" / "dataset.yaml",
        run_dir=run_dir,
        spot_check_dir=tmp_path / "outputs" / "spot_check",
    )

    training_status = status["b4_training_run"]
    assert training_status["status"] == "invalid"
    assert "non-finite" in training_status["message"]


def test_track_b_status_cli_prints_all_gate_labels(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(
        [
            "--splits-dir",
            str(tmp_path / "splits"),
            "--dataset-yaml",
            str(tmp_path / "splits" / "dataset.yaml"),
            "--run-dir",
            str(tmp_path / "runs"),
            "--spot-check-dir",
            str(tmp_path / "spot-check"),
        ]
    ) == 0

    output = capsys.readouterr().out
    assert "CP1 COCO splits" in output
    assert "B1 YOLO dataset" in output
    assert "B4 training run" in output
    assert "B5 spot check" in output


def test_collect_track_b_status_rejects_empty_spot_check_summary(
    tmp_path: Path,
) -> None:
    spot_check_dir = tmp_path / "outputs" / "spot_check"
    spot_check_dir.mkdir(parents=True)
    (spot_check_dir / "summary.json").write_text("[]", encoding="utf-8")

    status = collect_track_b_status(
        splits_dir=tmp_path / "splits",
        dataset_yaml=tmp_path / "splits" / "dataset.yaml",
        run_dir=tmp_path / "runs" / "road_damage_seg",
        spot_check_dir=spot_check_dir,
    )

    assert status["b5_spot_check"]["status"] == "pending"
    assert "incomplete" in status["b5_spot_check"]["message"]


def _write_yolo_dataset(root: Path) -> None:
    for split in ("train", "val", "test"):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        (root / split / "annotations.json").write_text("{}", encoding="utf-8")
        (image_dir / f"{split}_001.jpg").write_bytes(b"fake")
        (label_dir / f"{split}_001.txt").write_text(
            "0 0.0 0.0 1.0 0.0 1.0 1.0",
            encoding="utf-8",
        )

    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root.resolve()),
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "nc": 1,
                "names": ["D00"],
            }
        ),
        encoding="utf-8",
    )


def _write_run_dir(
    root: Path,
    *,
    epoch: int,
    configured_epochs: int,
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
            "epoch,train/box_loss,train/seg_loss,train/cls_loss,train/dfl_loss,"
            "val/box_loss,val/seg_loss,val/cls_loss,val/dfl_loss,"
            "metrics/mAP50(M),metrics/mAP50-95(M),"
            "metrics/precision(M),metrics/recall(M)\n"
            f"{epoch},1.0,0.9,0.8,0.7,1.1,1.0,0.9,0.8,"
            "0.1000,0.0500,0.2000,0.3000\n"
        ),
        encoding="utf-8",
    )
    return run_dir
