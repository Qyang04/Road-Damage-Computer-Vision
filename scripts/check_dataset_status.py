"""Report Track A dataset pipeline status: download -> merge -> split.

Safe to run at any time, including while a download is still in progress -
re-run it to watch the raw image counts grow. Shows, for each stage, what
exists on disk and how it compares to the expected numbers.

Usage:
    python scripts/check_dataset_status.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.downloader import EXPECTED_IMAGE_COUNTS  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(
        1 for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def report_raw(raw_dir: Path) -> None:
    print("=" * 60)
    print("STAGE 1 - Raw Roboflow downloads (data/raw)")
    print("=" * 60)
    if not raw_dir.exists():
        print("[ ] data/raw does not exist - run: python -m src.data.downloader")
        return

    total = 0
    for name, expected in EXPECTED_IMAGE_COUNTS.items():
        ds_dir = raw_dir / f"{name}_road_damage"
        n = count_images(ds_dir)
        total += n
        ann_files = list(ds_dir.rglob("_annotations.coco.json")) if ds_dir.exists() else []
        if n == 0:
            status = "[ ] not started"
        elif n < expected:
            status = f"[~] downloading... {n / expected:5.1%}"
        else:
            status = "[x] complete    "
        print(
            f"  {status}  {name:<8} {n:>6}/{expected} images, "
            f"{len(ann_files)} annotation file(s)"
        )
    print(f"  Total: {total} / {sum(EXPECTED_IMAGE_COUNTS.values())} expected (~20,359)")


def report_merged(merged_dir: Path) -> None:
    print("=" * 60)
    print("STAGE 2 - Merged + deduplicated (data/merged)")
    print("=" * 60)
    instances = merged_dir / "annotations" / "instances.json"
    if not instances.exists():
        print("[ ] no merged dataset - run: python -m src.data.merger")
        return

    with instances.open(encoding="utf-8") as f:
        coco = json.load(f)
    n_on_disk = count_images(merged_dir / "images")
    print(f"  [x] {len(coco['images'])} images in COCO JSON, {n_on_disk} on disk")
    print(f"      {len(coco['annotations'])} annotations, {len(coco['categories'])} categories")
    if len(coco["images"]) != n_on_disk:
        print("  [!] JSON image count and files on disk disagree - re-run the merger")


def report_splits(splits_dir: Path, class_names: dict) -> None:
    print("=" * 60)
    print("STAGE 3 - Train/val/test splits (data/splits)")
    print("=" * 60)
    if not any(
        (splits_dir / s / "annotations.json").exists() for s in ("train", "val", "test")
    ):
        print("[ ] no splits - run: python -m src.data.splitter")
        return

    totals = {}
    per_split_dist: dict[str, Counter] = {}
    for split in ("train", "val", "test"):
        split_dir = splits_dir / split
        ann_path = split_dir / "annotations.json"
        n_disk = count_images(split_dir / "images")
        if not ann_path.exists():
            print(f"  [!] {split}: {n_disk} images on disk but no annotations.json")
            continue
        with ann_path.open(encoding="utf-8") as f:
            coco = json.load(f)
        totals[split] = len(coco["images"])
        per_split_dist[split] = Counter(a["category_id"] for a in coco["annotations"])
        match = "" if n_disk == len(coco["images"]) else "  [!] disk/JSON mismatch"
        print(
            f"  [x] {split:<5} {len(coco['images']):>6} images "
            f"({n_disk} on disk), {len(coco['annotations'])} annotations{match}"
        )

    grand = sum(totals.values())
    if grand:
        ratios = "  /  ".join(
            f"{s}: {n / grand:.1%}" for s, n in totals.items()
        )
        print(f"      Ratios -> {ratios}  (target 70% / 15% / 15%)")

    if per_split_dist:
        print("\n      Per-class annotation counts:")
        header = f"      {'class':<8}" + "".join(f"{s:>8}" for s in per_split_dist)
        print(header)
        for cls_id in sorted(class_names):
            row = f"      {class_names[cls_id]:<8}" + "".join(
                f"{per_split_dist[s].get(cls_id, 0):>8}" for s in per_split_dist
            )
            print(row)


def main() -> None:
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    report_raw(ROOT / cfg["paths"]["data_raw"])
    print()
    report_merged(ROOT / cfg["paths"]["data_merged"])
    print()
    report_splits(ROOT / cfg["paths"]["data_splits"], cfg["classes"])


if __name__ == "__main__":
    main()
