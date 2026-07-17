"""Tests for the Mask R-CNN training CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.models.maskrcnn.training_cli import run_from_args


class Recorder:
    def __init__(self, name: str, calls: list) -> None:
        self.name = name
        self.calls = calls

    def __call__(self, *args, **kwargs):
        self.calls.append((self.name, args, kwargs))
        return {"launched": self.name}


@pytest.fixture()
def calls() -> list:
    return []


@pytest.fixture()
def fakes(calls):
    return dict(
        train_func=Recorder("train", calls),
        train_phase_func=Recorder("train_phase", calls),
        train_stub_func=Recorder("train_stub", calls),
    )


def _write_config(tmp_path: Path, data_splits: Path) -> Path:
    with open("config.yaml", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    config["paths"]["data_splits"] = str(data_splits)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_stub_mode_launches_stub_training_on_stub_data(calls, fakes):
    run_from_args(["--mode", "stub"], **fakes)

    (call,) = calls
    name, args, kwargs = call
    assert name == "train_stub"
    assert kwargs["data_root"] == "data/stub"


def test_real_mode_requires_cp1_annotations(tmp_path, fakes):
    config_path = _write_config(tmp_path, tmp_path / "splits")

    with pytest.raises(FileNotFoundError, match="CP1"):
        run_from_args(["--mode", "real", "--config", str(config_path)], **fakes)


def test_real_mode_defaults_to_both_phases(tmp_path, calls, fakes):
    splits = tmp_path / "splits"
    (splits / "train").mkdir(parents=True)
    (splits / "train" / "annotations.json").write_text("{}", encoding="utf-8")
    config_path = _write_config(tmp_path, splits)

    run_from_args(["--mode", "real", "--config", str(config_path)], **fakes)

    (call,) = calls
    name, args, kwargs = call
    assert name == "train"
    assert kwargs["data_root"] == splits


def test_real_mode_phase_flag_runs_a_single_phase(tmp_path, calls, fakes):
    splits = tmp_path / "splits"
    (splits / "train").mkdir(parents=True)
    (splits / "train" / "annotations.json").write_text("{}", encoding="utf-8")
    config_path = _write_config(tmp_path, splits)

    run_from_args(
        ["--mode", "real", "--config", str(config_path), "--phase", "2"], **fakes
    )

    (call,) = calls
    name, args, kwargs = call
    assert name == "train_phase"
    assert args[1] == 2
