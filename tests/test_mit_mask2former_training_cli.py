"""Tests for the MiT-Mask2Former bounded-training command line."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest  # type: ignore[reportMissingImports]

from src.models.mit_mask2former.training_cli import main


def test_training_launcher_sets_cublas_determinism_before_python() -> None:
    launcher = Path("scripts/run_training_mit_mask2former.sh").read_text(
        encoding="utf-8"
    )

    export = 'export CUBLAS_WORKSPACE_CONFIG=":4096:8"'
    invocation = (
        '"$PYTHON_BIN" -m src.models.mit_mask2former.training_cli "$@"'
    )
    assert export in launcher
    assert launcher.index(export) < launcher.index(invocation)


def test_training_cli_maps_build_arguments_without_starting_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_config = tmp_path / "config.yaml"
    project_config.write_text(
        "classes:\n"
        "  0: Pothole\n"
        "  1: Manhole\n"
        "  2: Alligator Crack\n"
        "  3: Patch\n"
        "mit_mask2former: {}\n",
        encoding="utf-8",
    )
    observed: dict[str, Any] = {}

    def runner(config: dict[str, Any], spec: Any, **kwargs: Any) -> dict[str, object]:
        observed.update(config=config, spec=spec, **kwargs)
        return {
            "status": "pass",
            "mode": "build",
            "runner_started": False,
            "config_path": str(tmp_path / "resolved.py"),
            "run_manifest": str(tmp_path / "manifest.json"),
        }

    exit_code = main(
        [
            "--mode",
            "build",
            "--dataset-name",
            "stage-b-six-class-overfit",
            "--config",
            str(project_config),
            "--data-root",
            str(tmp_path / "data"),
            "--ann-file",
            "overfit/annotations.json",
            "--image-prefix",
            "train/images",
            "--subset-manifest",
            str(tmp_path / "subset.json"),
            "--checkpoint",
            str(tmp_path / "mit_b0.pth"),
            "--work-dir",
            str(tmp_path / "run"),
            "--device",
            "0",
        ],
        runner=runner,
    )

    assert exit_code == 0
    assert observed["mode"] == "build"
    assert observed["resume"] is False
    assert observed["device"] == 0
    assert observed["spec"].name == "stage-b-six-class-overfit"
    assert observed["spec"].ann_file == "overfit/annotations.json"
    assert observed["spec"].classes == (
        "Pothole",
        "Manhole",
        "Alligator Crack",
        "Patch",
    )
    assert "[OK] MiT-Mask2Former build gate passed" in capsys.readouterr().out


def test_training_cli_maps_real_mode_to_full_train_and_validation_splits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_config = tmp_path / "config.yaml"
    project_config.write_text(
        "classes:\n"
        "  0: Pothole\n"
        "  1: Manhole\n"
        "  2: Alligator Crack\n"
        "  3: Patch\n"
        "  4: Longitudinal Crack\n"
        "  5: Transverse Crack\n"
        "mit_mask2former: {}\n",
        encoding="utf-8",
    )
    observed: dict[str, Any] = {}

    def full_runner(
        config: dict[str, Any],
        train_spec: Any,
        **kwargs: Any,
    ) -> dict[str, object]:
        observed.update(config=config, train_spec=train_spec, **kwargs)
        return {
            "status": "pass",
            "mode": "real",
            "runner_started": True,
            "config_path": str(tmp_path / "resolved.py"),
            "run_manifest": str(tmp_path / "manifest.json"),
            "latest_checkpoint": str(tmp_path / "epoch_50.pth"),
        }

    exit_code = main(
        [
            "--mode",
            "real",
            "--dataset-name",
            "stage-b-six-class-full-v1",
            "--config",
            str(project_config),
            "--data-root",
            str(tmp_path / "data"),
            "--train-ann-file",
            "train/annotations.json",
            "--train-image-prefix",
            "train/images",
            "--val-ann-file",
            "val/annotations.json",
            "--val-image-prefix",
            "val/images",
            "--checkpoint",
            str(tmp_path / "mit_b0.pth"),
            "--work-dir",
            str(tmp_path / "real"),
            "--device",
            "0",
            "--resume",
        ],
        runner=lambda *args, **kwargs: pytest.fail("overfit runner must not start"),
        full_runner=full_runner,
    )

    assert exit_code == 0
    assert observed["resume"] is True
    assert observed["device"] == 0
    assert observed["train_spec"].name == "stage-b-six-class-full-v1"
    assert observed["train_spec"].ann_file == "train/annotations.json"
    assert observed["train_spec"].image_prefix == "train/images"
    assert observed["validation_spec"].name == (
        "stage-b-six-class-full-v1-validation"
    )
    assert observed["validation_spec"].ann_file == "val/annotations.json"
    assert observed["validation_spec"].image_prefix == "val/images"
    assert observed["train_spec"].classes == observed["validation_spec"].classes
    output = capsys.readouterr().out
    assert "Mode: real" in output
    assert "Latest checkpoint:" in output
    assert "[OK] MiT-Mask2Former real gate passed" in output


def test_training_cli_reports_overfit_completion_without_claiming_metric_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_config = tmp_path / "config.yaml"
    project_config.write_text(
        "classes:\n"
        "  0: Alligator Crack\n"
        "  1: Longitudinal Crack\n"
        "  2: Transverse Crack\n",
        encoding="utf-8",
    )

    def runner(*args: Any, **kwargs: Any) -> dict[str, object]:
        return {
            "status": "pass",
            "mode": "overfit",
            "runner_started": True,
            "config_path": str(tmp_path / "resolved.py"),
            "run_manifest": str(tmp_path / "manifest.json"),
            "latest_checkpoint": str(tmp_path / "iter_1000.pth"),
        }

    assert (
        main(
            [
                "--mode",
                "overfit",
                "--config",
                str(project_config),
            ],
            runner=runner,
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "[OK] MiT-Mask2Former overfit run completed" in output
    assert "Numerical mask AP50 gate requires separate verification" in output
    assert "overfit gate passed" not in output


def test_training_cli_rejects_resume_outside_overfit_mode(capsys) -> None:
    assert main(["--mode", "smoke", "--resume"], runner=lambda *a, **k: {}) == 2
    assert "--resume is only valid" in capsys.readouterr().err


def test_training_cli_rejects_blank_dataset_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_config = tmp_path / "config.yaml"
    project_config.write_text("classes:\n  0: Pothole\n", encoding="utf-8")

    exit_code = main(
        [
            "--mode",
            "build",
            "--dataset-name",
            "   ",
            "--config",
            str(project_config),
        ],
        runner=lambda *args, **kwargs: pytest.fail("runner must not start"),
    )

    assert exit_code == 2
    assert "dataset name must not be empty" in capsys.readouterr().err


def test_training_cli_reports_runner_failure(capsys) -> None:
    def fail(*args: Any, **kwargs: Any) -> dict[str, object]:
        raise RuntimeError("runner failed")

    assert main(["--mode", "build"], runner=fail) == 2
    assert capsys.readouterr().err == "ERROR: RuntimeError: runner failed\n"
