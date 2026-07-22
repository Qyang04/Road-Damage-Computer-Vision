"""Report Track A dataset pipeline status: raw sources -> merged -> split.

Safe to run at any time. Shows, for each stage, what exists on disk and
how it compares to expectations. Designed to run equally well locally,
on the HPC, or in a Google Colab cell (see COLAB_SETUP_GUIDE.md).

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

from src.data.merge_sources import discover_roboflow_annotation_files  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(
        1 for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def report_raw_kaggle(raw_dir: Path, expected: int) -> None:
    print("=" * 60)
    print("STAGE 1a - Raw Kaggle dataset (data/raw/kaggle_road_damage)")
    print("=" * 60)
    ds_dir = raw_dir / "kaggle_road_damage"
    coco_path = ds_dir / "annotations_coco.json"
    if not ds_dir.exists() or not coco_path.exists():
        print(
            "[ ] not found - download the Kaggle dataset manually and place it at "
            f"{ds_dir} (see COLAB_SETUP_GUIDE.md)"
        )
        return

    n = count_images(ds_dir / "images")
    status = "[x] complete    " if n >= expected else f"[~] {n / expected:5.1%}"
    print(f"  {status}  {n:>6}/{expected} images, annotations_coco.json present")

    labels_dir = ds_dir / "labels"
    n_label_files = len(list(labels_dir.glob("*.txt"))) if labels_dir.exists() else 0
    if n_label_files == 0:
        print(
            "  [!] labels/ is missing or empty — annotations_coco.json has no "
            "segmentation field (bbox only), so instance segmentation needs "
            "labels/*.txt polygons. Upload labels/ before running kaggle_prepare."
        )
    else:
        print(f"  [x] labels/  {n_label_files} polygon files present")

    with coco_path.open(encoding="utf-8") as f:
        coco = json.load(f)
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    dist = Counter(a["category_id"] for a in coco["annotations"])
    print("      Raw class distribution (includes Crack, before filtering):")
    for cid, name in sorted(cat_names.items()):
        print(f"        {name:<10} {dist.get(cid, 0)}")


def report_raw_rdd(raw_dir: Path, expected: int) -> None:
    print("=" * 60)
    print("STAGE 1b - Raw RDD Dataset 11 (data/raw/rdd_road_damage)")
    print("=" * 60)
    ds_dir = raw_dir / "rdd_road_damage"
    ann_files = discover_roboflow_annotation_files(ds_dir) if ds_dir.exists() else []
    if not ann_files:
        print(
            "[ ] not found - download RDD Dataset 11 (version v2, COCO "
            f"Segmentation export) and place it at {ds_dir} (see COLAB_SETUP_GUIDE.md)"
        )
        return

    n = count_images(ds_dir)
    status = "[x] complete    " if n >= expected else f"[~] {n / expected:5.1%}"
    print(f"  {status}  {n:>6}/{expected} images, {len(ann_files)} annotation file(s)")

    dist: Counter = Counter()
    cat_names: dict[int, str] = {}
    for ann_path in ann_files:
        with ann_path.open(encoding="utf-8") as f:
            coco = json.load(f)
        cat_names.update({c["id"]: c["name"] for c in coco["categories"]})
        dist.update(a["category_id"] for a in coco["annotations"])
    print("      Raw class distribution (all classes kept from this source):")
    for cid, name in sorted(cat_names.items()):
        print(f"        {name:<16} {dist.get(cid, 0)}")


def report_kaggle_prepared(prepared_dir: Path) -> None:
    print("=" * 60)
    print("STAGE 2a - Kaggle Crack removed (data/prepared/kaggle)")
    print("=" * 60)
    instances = prepared_dir / "annotations" / "instances.json"
    if not instances.exists():
        print("[ ] not prepared yet - run: python -m src.data.kaggle_prepare")
        return

    with instances.open(encoding="utf-8") as f:
        coco = json.load(f)
    n_on_disk = count_images(prepared_dir / "images")
    print(f"  [x] {len(coco['images'])} images in COCO JSON, {n_on_disk} on disk")
    print(
        f"      {len(coco['annotations'])} annotations, "
        f"classes: {[c['name'] for c in coco['categories']]}"
    )
    if len(coco["images"]) != n_on_disk:
        print("  [!] JSON image count and files on disk disagree - re-run kaggle_prepare")


def report_merged(merged_dir: Path) -> None:
    print("=" * 60)
    print("STAGE 2b - Merged multi-source dataset (data/merged)")
    print("=" * 60)
    instances = merged_dir / "annotations" / "instances.json"
    if not instances.exists():
        print("[ ] no merged dataset - run: python -m src.data.merge_sources")
        return

    with instances.open(encoding="utf-8") as f:
        coco = json.load(f)
    n_on_disk = count_images(merged_dir / "images")
    print(f"  [x] {len(coco['images'])} images in COCO JSON, {n_on_disk} on disk")
    dist = Counter(a["category_id"] for a in coco["annotations"])
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    print(f"      {len(coco['annotations'])} annotations across {len(coco['categories'])} classes:")
    for cid, name in sorted(cat_names.items()):
        print(f"        {name:<16} {dist.get(cid, 0)}")
    if len(coco["images"]) != n_on_disk:
        print("  [!] JSON image count and files on disk disagree - re-run merge_sources")

    dedup_log = merged_dir / "dedup_log.csv"
    if dedup_log.exists():
        n_rows = sum(1 for _ in dedup_log.open(encoding="utf-8")) - 1
        print(f"      Dedup log: {n_rows} cross-source duplicates removed -> {dedup_log}")
        print("      Review samples: python scripts/inspect_duplicates.py")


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
        header = f"      {'class':<16}" + "".join(f"{s:>8}" for s in per_split_dist)
        print(header)
        for cls_id in sorted(class_names):
            row = f"      {class_names[cls_id]:<16}" + "".join(
                f"{per_split_dist[s].get(cls_id, 0):>8}" for s in per_split_dist
            )
            print(row)


def main() -> None:
    with (ROOT / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    report_raw_kaggle(ROOT / cfg["paths"]["data_raw"], cfg["dataset"]["expected_raw_images_kaggle"])
    print()
    report_raw_rdd(ROOT / cfg["paths"]["data_raw"], cfg["dataset"]["expected_raw_images_rdd"])
    print()
    report_kaggle_prepared(ROOT / cfg["paths"]["data_kaggle_prepared"])
    print()
    report_merged(ROOT / cfg["paths"]["data_merged"])
    print()
    report_splits(ROOT / cfg["paths"]["data_splits"], cfg["classes"])


if __name__ == "__main__":
    main()
