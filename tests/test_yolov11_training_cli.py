"""Tests for the YOLOv11 training launcher."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.models.yolov11.training_cli import main, run_from_args


def test_stub_mode_prepares_stub_dataset_and_calls_train_stub(tmp_path: Path) -> None:
    calls: dict[str, object] = {}
    dataset_yaml = tmp_path / "yolov11_stub" / "dataset.yaml"

    def fake_prepare_stub_dataset(
        stub_dir: str | Path,
        output_dir: str | Path,
        class_names: list[str],
        *,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        seed: int = 42,
    ) -> Path:
        calls["prepare"] = {
            "stub_dir": str(stub_dir),
            "output_dir": str(output_dir),
            "class_names": class_names,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "seed": seed,
        }
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        dataset_yaml.write_text("path: stub\n", encoding="utf-8")
        return dataset_yaml

    def fake_train_stub(config: dict, dataset_yaml_path: str, *, device_override=None):
        calls["train_stub"] = {
            "config": config,
            "dataset_yaml_path": dataset_yaml_path,
            "device_override": device_override,
        }
        return "stub-result"

    result = run_from_args(
        [
            "--mode",
            "stub",
            "--dataset-yaml",
            str(dataset_yaml),
            "--device",
            "cpu",
        ],
        prepare_stub_dataset_func=fake_prepare_stub_dataset,
        train_stub_func=fake_train_stub,
    )

    assert result == "stub-result"
    assert calls["prepare"]["stub_dir"] == "data/stub"
    assert calls["prepare"]["output_dir"] == str(dataset_yaml.parent)
    assert calls["prepare"]["class_names"] == [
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
    ]
    assert calls["train_stub"]["dataset_yaml_path"] == str(dataset_yaml)
    assert calls["train_stub"]["device_override"] == "cpu"


def test_real_mode_requires_cp1_dataset_yaml(tmp_path: Path) -> None:
    missing_dataset_yaml = tmp_path / "missing" / "dataset.yaml"

    with pytest.raises(FileNotFoundError, match="CP1"):
        run_from_args(["--mode", "real", "--dataset-yaml", str(missing_dataset_yaml)])


def test_main_returns_zero_after_successful_stub_run(tmp_path: Path) -> None:
    dataset_yaml = tmp_path / "yolov11_stub" / "dataset.yaml"

    def fake_prepare_stub_dataset(*args, **kwargs) -> Path:
        dataset_yaml.parent.mkdir(parents=True, exist_ok=True)
        dataset_yaml.write_text("path: stub\n", encoding="utf-8")
        return dataset_yaml

    def fake_train_stub(*args, **kwargs):
        return object()

    exit_code = main(
        ["--mode", "stub", "--dataset-yaml", str(dataset_yaml)],
        prepare_stub_dataset_func=fake_prepare_stub_dataset,
        train_stub_func=fake_train_stub,
    )

    assert exit_code == 0
