"""Download and transactionally activate a verified HPC dataset snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import yaml

SPLIT_NAMES = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
Downloader = Callable[[str, Path], None]


def _load_expected_classes(config_path: Path) -> tuple[str, ...]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise ValueError(f"Project config must be a mapping: {config_path}")
    classes = config.get("classes")
    if not isinstance(classes, Mapping) or not classes:
        raise ValueError(f"Project config must declare classes: {config_path}")
    if not all(isinstance(key, int) for key in classes):
        raise ValueError("Project class IDs must be integers")
    ordered_ids = sorted(classes)
    if ordered_ids != list(range(len(ordered_ids))):
        raise ValueError("Project class IDs must be contiguous from zero")
    names = tuple(str(classes[class_id]).strip() for class_id in ordered_ids)
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Project class names must be non-empty and unique")
    return names


def _load_coco(annotation_path: Path) -> dict[str, list[dict[str, Any]]]:
    try:
        document = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid COCO JSON: {annotation_path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"COCO document must be an object: {annotation_path}")
    for key in ("images", "annotations", "categories"):
        records = document.get(key)
        if not isinstance(records, list) or not all(
            isinstance(record, dict) for record in records
        ):
            raise ValueError(f"COCO {key} must be a list of objects: {annotation_path}")
    return cast(dict[str, list[dict[str, Any]]], document)


def _validate_categories(
    categories: list[dict[str, Any]],
    expected_classes: tuple[str, ...],
    split: str,
) -> set[int]:
    observed = sorted(
        (
            (category.get("id"), str(category.get("name", "")).strip())
            for category in categories
        ),
        key=lambda item: str(item[0]),
    )
    expected = list(enumerate(expected_classes))
    if observed != expected:
        raise ValueError(
            f"{split} categories do not match config.yaml: expected {expected}, "
            f"observed {observed}"
        )
    return set(range(len(expected_classes)))


def _referenced_image_paths(
    images: list[dict[str, Any]],
    image_dir: Path,
    split: str,
) -> tuple[set[int], set[Path]]:
    image_ids: set[int] = set()
    paths: set[Path] = set()
    image_root = image_dir.resolve()
    for image in images:
        image_id = image.get("id")
        file_name = image.get("file_name")
        if not isinstance(image_id, int) or image_id in image_ids:
            raise ValueError(f"{split} contains an invalid or duplicate image ID")
        if not isinstance(file_name, str) or not file_name.strip():
            raise ValueError(f"{split} image {image_id} has no valid file_name")
        relative_path = Path(file_name)
        if relative_path.is_absolute():
            raise ValueError(f"{split} image path must be relative: {file_name}")
        resolved = (image_dir / relative_path).resolve()
        if not resolved.is_relative_to(image_root):
            raise ValueError(f"{split} image path escapes its images directory")
        image_ids.add(image_id)
        paths.add(resolved)
    return image_ids, paths


def _validate_annotations(
    annotations: list[dict[str, Any]],
    image_ids: set[int],
    category_ids: set[int],
    split: str,
) -> None:
    annotation_ids: set[int] = set()
    for annotation in annotations:
        annotation_id = annotation.get("id")
        if not isinstance(annotation_id, int) or annotation_id in annotation_ids:
            raise ValueError(f"{split} contains an invalid or duplicate annotation ID")
        if annotation.get("image_id") not in image_ids:
            raise ValueError(f"{split} annotation {annotation_id} has an unknown image")
        if annotation.get("category_id") not in category_ids:
            raise ValueError(f"{split} annotation {annotation_id} has an unknown category")
        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, (list, dict)) or not segmentation:
            raise ValueError(
                f"{split} annotation {annotation_id} has no instance segmentation"
            )
        annotation_ids.add(annotation_id)


def _validate_split(
    dataset_root: Path,
    split: str,
    expected_classes: tuple[str, ...],
) -> dict[str, int]:
    split_dir = dataset_root / split
    annotation_path = split_dir / "annotations.json"
    image_dir = split_dir / "images"
    if not annotation_path.is_file() or not image_dir.is_dir():
        raise ValueError(f"{split} must contain annotations.json and images/")
    coco = _load_coco(annotation_path)
    category_ids = _validate_categories(coco["categories"], expected_classes, split)
    image_ids, referenced = _referenced_image_paths(coco["images"], image_dir, split)
    missing = {path for path in referenced if not path.is_file()}
    if missing:
        raise ValueError(f"{split} is missing {len(missing)} referenced image file(s)")
    on_disk = {
        path.resolve()
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if on_disk != referenced:
        raise ValueError(
            f"{split} disk/JSON image mismatch: JSON={len(referenced)}, "
            f"disk={len(on_disk)}"
        )
    _validate_annotations(coco["annotations"], image_ids, category_ids, split)
    return {"images": len(coco["images"]), "annotations": len(coco["annotations"])}


def validate_split_dataset(
    dataset_root: str | Path,
    config_path: str | Path,
) -> dict[str, Any]:
    """Validate taxonomy, COCO references, image files, and instance masks."""

    root = Path(dataset_root).resolve()
    expected_classes = _load_expected_classes(Path(config_path).resolve())
    splits = {
        split: _validate_split(root, split, expected_classes) for split in SPLIT_NAMES
    }
    return {"classes": list(expected_classes), "splits": splits}


def _find_dataset_root(staging: Path) -> Path:
    def looks_valid(candidate: Path) -> bool:
        return all((candidate / split / "annotations.json").is_file() for split in SPLIT_NAMES)

    candidates = [staging, *(path for path in staging.iterdir() if path.is_dir())]
    matches = [candidate for candidate in candidates if looks_valid(candidate)]
    if len(matches) != 1:
        raise ValueError(
            "Downloaded archive must contain exactly one train/val/test dataset root"
        )
    return matches[0]


def _run_gdown(url: str, staging: Path) -> None:
    """Download one shared zip file and unpack it into ``staging``.

    Deliberately not ``gdown --folder``: Google Drive applies its
    per-file download quota across an entire folder-download session, so
    a folder with thousands of small dataset images reliably throttles
    partway through. A single zip file has no such per-file quota to
    trip, and ``--continue`` still lets an interrupted single-file
    download resume rather than restart from zero.
    """
    archive_path = staging / "_download.zip"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gdown",
            "--fuzzy",
            "--continue",
            url,
            "-O",
            str(archive_path),
        ],
        check=True,
    )
    shutil.unpack_archive(str(archive_path), str(staging))
    archive_path.unlink()


def _staging_path(url: str, target: Path) -> Path:
    fingerprint = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return target.parent / f".splits-download-{fingerprint}"


def _activate_dataset(candidate: Path, target: Path) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to replace symlinked dataset target: {target}")
    backup = target.parent / f".splits-backup-{uuid.uuid4().hex}"
    previous_moved = False
    try:
        if target.exists():
            os.replace(target, backup)
            previous_moved = True
        os.replace(candidate, target)
    except Exception:
        if previous_moved and backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def fetch_dataset(
    url: str,
    *,
    target: str | Path,
    config_path: str | Path,
    downloader: Downloader = _run_gdown,
) -> dict[str, Any]:
    """Download to staging, validate, and replace the target only after success."""

    if not url.strip():
        raise ValueError("Google Drive zip file URL or ID must not be empty")
    target_path = Path(target).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    staging = _staging_path(url, target_path).resolve()
    staging.mkdir(exist_ok=True)
    activated = False
    try:
        downloader(url, staging)
        candidate = _find_dataset_root(staging)
        report = validate_split_dataset(candidate, config_path)
        _activate_dataset(candidate, target_path)
        activated = True
        return report
    except Exception:
        print(
            f"[INFO] Partial download retained for retry: {staging}",
            file=sys.stderr,
        )
        raise
    finally:
        if activated and staging.exists():
            shutil.rmtree(staging)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Public Google Drive file URL or ID (a shared splits.zip)")
    parser.add_argument("--target", type=Path, default=Path("data/splits"))
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report = fetch_dataset(
            args.url,
            target=args.target,
            config_path=args.config,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    print(f"[OK] Verified dataset activated at {args.target.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
