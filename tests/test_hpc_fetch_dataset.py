"""Regression tests for transactional HPC dataset downloads."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from scripts import fetch_hpc_dataset as fetch_module
from scripts.fetch_hpc_dataset import fetch_dataset, validate_split_dataset


CLASSES = ("Pothole", "Manhole", "Alligator Crack", "Patch")
SPLITS = ("train", "val", "test")


def _write_config(path: Path) -> None:
    path.write_text(
        yaml.safe_dump({"classes": dict(enumerate(CLASSES))}, sort_keys=False),
        encoding="utf-8",
    )


def _write_dataset(root: Path, *, omit_train_image: bool = False) -> None:
    categories = [
        {"id": index, "name": name} for index, name in enumerate(CLASSES)
    ]
    for split_index, split in enumerate(SPLITS):
        split_dir = root / split
        image_dir = split_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        image_name = f"{split}.jpg"
        if not (omit_train_image and split == "train"):
            (image_dir / image_name).write_bytes(b"fixture")
        coco = {
            "images": [
                {
                    "id": split_index + 1,
                    "file_name": image_name,
                    "width": 10,
                    "height": 8,
                }
            ],
            "categories": categories,
            "annotations": [
                {
                    "id": split_index + 1,
                    "image_id": split_index + 1,
                    "category_id": 0,
                    "segmentation": [[1, 1, 8, 1, 8, 6, 1, 6]],
                    "bbox": [1, 1, 7, 5],
                    "area": 35,
                    "iscrowd": 0,
                }
            ],
        }
        (split_dir / "annotations.json").write_text(
            json.dumps(coco),
            encoding="utf-8",
        )


def test_fetch_script_uses_current_gdown_without_destructive_predelete() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts/hpc_fetch_dataset.sh"
    script = script_path.read_text(encoding="utf-8")

    assert "--remaining-ok" not in script
    assert "rm -rf data/splits" not in script
    assert "check_dataset_status.py || true" not in script
    assert "scripts/fetch_hpc_dataset.py" in script


def test_validator_accepts_complete_four_class_instance_splits(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    dataset_root = tmp_path / "splits"
    _write_config(config_path)
    _write_dataset(dataset_root)

    report = validate_split_dataset(dataset_root, config_path)

    assert report["classes"] == list(CLASSES)
    assert report["splits"] == {
        split: {"images": 1, "annotations": 1} for split in SPLITS
    }


def test_failed_download_is_resumable_and_preserves_active_dataset(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    target = tmp_path / "data" / "splits"
    _write_config(config_path)
    target.mkdir(parents=True)
    (target / "existing.marker").write_text("keep", encoding="utf-8")

    staging_paths: list[Path] = []

    def incomplete_download(_url: str, staging: Path) -> None:
        staging_paths.append(staging)
        _write_dataset(staging, omit_train_image=True)

    with pytest.raises(ValueError, match="missing 1 referenced image"):
        fetch_dataset(
            "https://drive.google.com/drive/folders/fixture",
            target=target,
            config_path=config_path,
            downloader=incomplete_download,
        )

    assert (target / "existing.marker").read_text(encoding="utf-8") == "keep"
    retained = list(target.parent.glob(".splits-download-*"))
    assert retained == staging_paths

    def resumed_download(_url: str, staging: Path) -> None:
        staging_paths.append(staging)
        _write_dataset(staging)

    report = fetch_dataset(
        "https://drive.google.com/drive/folders/fixture",
        target=target,
        config_path=config_path,
        downloader=resumed_download,
    )

    assert staging_paths[0] == staging_paths[1]
    assert report["splits"]["train"] == {"images": 1, "annotations": 1}
    assert not (target / "existing.marker").exists()
    assert not list(target.parent.glob(".splits-download-*"))


def test_valid_nested_drive_folder_replaces_active_dataset(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    target = tmp_path / "data" / "splits"
    _write_config(config_path)
    target.mkdir(parents=True)
    (target / "existing.marker").write_text("replace", encoding="utf-8")

    def complete_download(_url: str, staging: Path) -> None:
        _write_dataset(staging / "splits")

    report = fetch_dataset(
        "https://drive.google.com/drive/folders/fixture",
        target=target,
        config_path=config_path,
        downloader=complete_download,
    )

    assert report["splits"]["train"] == {"images": 1, "annotations": 1}
    assert not (target / "existing.marker").exists()
    assert (target / "train" / "annotations.json").is_file()
    assert not list(target.parent.glob(".splits-download-*"))
    assert not list(target.parent.glob(".splits-backup-*"))


def test_gdown_command_downloads_single_zip_with_gdown_v6(
    monkeypatch,
    tmp_path: Path,
) -> None:
    observed: dict[str, object] = {}

    def run(command: list[str], *, check: bool) -> None:
        observed.update(command=command, check=check)
        # Simulate gdown having written the zip so unpack_archive succeeds.
        archive_path = Path(command[-1])
        shutil.make_archive(str(archive_path.with_suffix("")), "zip", tmp_path)
        os.replace(archive_path.with_suffix(".zip"), archive_path)

    monkeypatch.setattr(fetch_module.subprocess, "run", run)

    fetch_module._run_gdown("https://drive.google.com/file/d/fixture/view", tmp_path)

    command = observed["command"]
    assert isinstance(command, list)
    assert command[1:3] == ["-m", "gdown"]
    assert "--fuzzy" not in command
    assert "--folder" not in command
    assert "--continue" in command
    assert command[-2] == "-O"
    assert command[-1] == str(tmp_path / "_download.zip")
    assert observed["check"] is True
    # The zip itself is unpacked and then removed, not left alongside the extracted files.
    assert not (tmp_path / "_download.zip").exists()


def test_cli_returns_failure_without_claiming_success(monkeypatch, capsys) -> None:
    def fail_fetch(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise ValueError("incomplete snapshot")

    monkeypatch.setattr(fetch_module, "fetch_dataset", fail_fetch)

    assert fetch_module.main(["https://drive.google.com/folder"]) == 1
    captured = capsys.readouterr()
    assert "incomplete snapshot" in captured.err
    assert "[OK]" not in captured.out


def test_cli_reports_verified_activation(monkeypatch, capsys, tmp_path: Path) -> None:
    report = {
        "classes": list(CLASSES),
        "splits": {split: {"images": 1, "annotations": 1} for split in SPLITS},
    }
    monkeypatch.setattr(fetch_module, "fetch_dataset", lambda *_args, **_kwargs: report)
    target = tmp_path / "splits"

    exit_code = fetch_module.main(
        [
            "https://drive.google.com/folder",
            "--target",
            str(target),
            "--config",
            str(tmp_path / "config.yaml"),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert '"Pothole"' in captured.out
    assert f"[OK] Verified dataset activated at {target.resolve()}" in captured.out
