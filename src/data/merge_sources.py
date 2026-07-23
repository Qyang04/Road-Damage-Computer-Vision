"""Merge multiple prepared source datasets into one unified COCO dataset.

Track A2 (multi-source). Combines Kaggle's Crack-removed output
(Pothole, Manhole), the RDD Dataset 11 Roboflow export (Pothole,
Alligator Crack, Patch), and the manually-classified Pothole-Mix export
(Pothole, Alligator Crack, Longitudinal Crack, Transverse Crack; see
src/data/pothole_mix_prepare.py) into a single COCO JSON on a fixed
6-class taxonomy, matching categories across sources by normalized name
so e.g. "pothole" from all three sources collapses into one class
instead of three. Also deduplicates near-identical images across (and
within) sources via perceptual hashing — the same phash approach the
original 3-Roboflow-dataset pipeline used, reinstated now that this
project merges sources again.

Usage:
    python -m src.data.merge_sources
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import imagehash
from PIL import Image

# Fixed, deterministic ids so config.yaml's `classes` mapping never
# depends on which source happens to be scanned first.
CANONICAL_ORDER = [
    "Pothole", "Manhole", "Alligator Crack", "Patch",
    "Longitudinal Crack", "Transverse Crack",
]
CANONICAL_NAME_TO_ID = {name: i for i, name in enumerate(CANONICAL_ORDER)}

# Matching key: lowercase, hyphens/underscores collapsed to spaces.
# Covers Kaggle's "pothole"/"manhole", RDD's
# "pothole"/"alligator-crack"/"patch", and Pothole-Mix's
# "pothole"/"alligator crack"/"longitudinal crack"/"transverse crack".
_CANONICAL_BY_KEY = {name.lower().replace("-", " "): name for name in CANONICAL_ORDER}


def normalise_category_name(name: str) -> str | None:
    """Map a source category name onto the unified taxonomy, or None."""
    key = " ".join(name.strip().lower().replace("-", " ").replace("_", " ").split())
    return _CANONICAL_BY_KEY.get(key)


def discover_roboflow_annotation_files(source_root: str | Path) -> list[Path]:
    """Find every _annotations.coco.json under a Roboflow export root.

    Roboflow COCO exports place one file per train/valid/test subfolder
    (not one per dataset root), so this searches recursively; each
    JSON's parent directory is its images root.
    """
    return sorted(Path(source_root).rglob("_annotations.coco.json"))


def merge_datasets(
    sources: list[dict],
    output_dir: str | Path,
    hamming_threshold: int = 5,
) -> dict:
    """Merge N per-source COCO datasets into one, deduplicated across sources.

    Each entry in ``sources`` is
    ``{"coco_path": ..., "images_dir": ..., "source_name": ...}``.
    Images are copied into ``{output_dir}/images/`` with sequential
    names, annotations are remapped onto the unified taxonomy by
    category name, and near-duplicate images (phash Hamming distance
    <= ``hamming_threshold``), within or across sources, are dropped
    along with their annotations — same policy as the original
    single-source merger: a duplicated physical scene should only be
    counted once.
    """
    output_dir = Path(output_dir)
    images_out: list[dict] = []
    annotations_out: list[dict] = []
    categories_out = [
        {"id": i, "name": name, "supercategory": "damage"}
        for name, i in CANONICAL_NAME_TO_ID.items()
    ]

    seen_hashes: dict[str, int] = {}
    kept_source: dict[int, str] = {}
    image_id_counter = 0
    ann_id_counter = 0
    n_duplicates = 0
    unmapped_categories: set[str] = set()
    dedup_log: list[dict] = []

    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    for source in sources:
        coco_path = Path(source["coco_path"])
        images_dir = Path(source["images_dir"])
        source_name = source.get("source_name", coco_path.parent.name)

        with coco_path.open(encoding="utf-8") as f:
            coco = json.load(f)

        local_cat_map: dict[int, int] = {}
        mapping_log = []
        for cat in coco["categories"]:
            unified = normalise_category_name(cat["name"])
            if unified is not None:
                local_cat_map[cat["id"]] = CANONICAL_NAME_TO_ID[unified]
                mapping_log.append(f"'{cat['name']}' -> {unified}")
            else:
                unmapped_categories.add(cat["name"])
                mapping_log.append(f"'{cat['name']}' -> SKIPPED")
        print(f"[i] {source_name} ({coco_path}): categories {{{', '.join(mapping_log)}}}")

        local_img_id_map: dict[int, int] = {}
        for img in coco["images"]:
            img_path = images_dir / img["file_name"]
            if not img_path.exists():
                continue

            with Image.open(img_path) as pil_img:
                phash = imagehash.phash(pil_img)
            phash_str = str(phash)

            duplicate_of = None
            duplicate_dist = None
            for existing_hash, existing_id in seen_hashes.items():
                dist = phash - imagehash.hex_to_hash(existing_hash)
                if dist <= hamming_threshold:
                    duplicate_of = existing_id
                    duplicate_dist = dist
                    break

            if duplicate_of is not None:
                n_duplicates += 1
                dedup_log.append({
                    "dropped_path": str(img_path),
                    "kept_image_id": duplicate_of,
                    "kept_path": kept_source[duplicate_of],
                    "hamming_distance": duplicate_dist,
                })
                continue  # drop image AND its annotations

            new_id = image_id_counter
            image_id_counter += 1
            seen_hashes[phash_str] = new_id
            kept_source[new_id] = str(img_path)
            local_img_id_map[img["id"]] = new_id

            new_filename = f"img_{new_id:06d}{img_path.suffix.lower()}"
            shutil.copy(img_path, output_dir / "images" / new_filename)
            images_out.append({
                "id": new_id,
                "file_name": new_filename,
                "width": img["width"],
                "height": img["height"],
            })

        for ann in coco["annotations"]:
            if (
                ann["image_id"] not in local_img_id_map
                or ann["category_id"] not in local_cat_map
                or not ann.get("segmentation")
            ):
                continue
            annotations_out.append({
                "id": ann_id_counter,
                "image_id": local_img_id_map[ann["image_id"]],
                "category_id": local_cat_map[ann["category_id"]],
                "segmentation": ann["segmentation"],
                "bbox": ann["bbox"],
                "area": ann["area"],
                "iscrowd": 0,
            })
            ann_id_counter += 1

        print(f"[OK] Merged {source_name}: {coco_path}")

    merged = {
        "info": {"description": "Merged multi-source road damage dataset"},
        "categories": categories_out,
        "images": images_out,
        "annotations": annotations_out,
    }

    (output_dir / "annotations").mkdir(parents=True, exist_ok=True)
    with (output_dir / "annotations" / "instances.json").open("w", encoding="utf-8") as f:
        json.dump(merged, f)

    if dedup_log:
        log_path = output_dir / "dedup_log.csv"
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dedup_log[0].keys()))
            writer.writeheader()
            writer.writerows(dedup_log)
        print(f"[i] Dedup audit log ({len(dedup_log)} rows) -> {log_path}")

    if unmapped_categories:
        print(f"[!] Skipped categories not in the unified taxonomy: {sorted(unmapped_categories)}")
    print(
        f"[OK] Merged {len(images_out)} unique images "
        f"({n_duplicates} near-duplicates removed across sources), "
        f"{len(annotations_out)} annotations -> {output_dir}"
    )
    return merged


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Merge prepared source datasets")
    parser.add_argument(
        "--threshold", type=int, default=5,
        help="phash Hamming distance at or below which images count as "
             "duplicates across sources (default 5; lower = stricter)",
    )
    args = parser.parse_args()

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    kaggle_dir = Path(cfg["paths"]["data_kaggle_prepared"])
    sources = [{
        "coco_path": kaggle_dir / "annotations" / "instances.json",
        "images_dir": kaggle_dir / "images",
        "source_name": "kaggle",
    }]

    rdd_root = Path(cfg["paths"]["data_raw"]) / "rdd_road_damage"
    rdd_files = discover_roboflow_annotation_files(rdd_root)
    if not rdd_files:
        raise FileNotFoundError(
            f"No _annotations.coco.json found under {rdd_root} — download "
            "RDD Dataset 11 (version v2, COCO Segmentation export) and "
            "place it there first (see COLAB_SETUP_GUIDE.md)."
        )
    for ann_path in rdd_files:
        sources.append({
            "coco_path": ann_path,
            "images_dir": ann_path.parent,
            "source_name": "rdd",
        })

    pothole_mix_dir = Path(cfg["paths"]["data_pothole_mix_prepared"])
    pothole_mix_coco = pothole_mix_dir / "annotations" / "instances.json"
    if pothole_mix_coco.exists():
        sources.append({
            "coco_path": pothole_mix_coco,
            "images_dir": pothole_mix_dir / "images",
            "source_name": "pothole_mix",
        })
    else:
        print(
            f"[!] {pothole_mix_coco} not found — skipping Pothole-Mix source. "
            "Run `python -m src.data.pothole_mix_prepare` first if you want "
            "it included (see COLAB_SETUP_GUIDE.md)."
        )

    merge_datasets(sources, cfg["paths"]["data_merged"], hamming_threshold=args.threshold)
