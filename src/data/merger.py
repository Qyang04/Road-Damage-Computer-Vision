"""Merge and deduplicate source datasets.

Track A2. Merges the three raw Roboflow datasets into a single deduplicated
COCO JSON, normalising class IDs to the unified 10-class taxonomy by
category name. Deduplication uses perceptual hashing (phash) with a Hamming
distance threshold.

Usage:
    python -m src.data.merger
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import imagehash
from PIL import Image

CLASS_NAME_TO_ID = {
    "D00": 0, "D01": 1, "D0w0": 2, "D10": 3, "D11": 4,
    "D20": 5, "D40": 6, "D43": 7, "D44": 8, "D50": 9,
}

# Aliases across the three Roboflow taxonomies (keys are lowercased before
# lookup). UAG uses plain-English names; "s" is an unlabeled junk class we
# deliberately skip. Extend as further names are discovered after download.
CLASS_NAME_ALIASES = {
    "d0w0": "D0w0",
    # UAG (road-damage-tmjyb) plain-English taxonomy:
    "longitudinal cracking": "D00",
    "lateral cracking": "D10",       # lateral == transverse
    "alligator cracking": "D20",
    "pothole": "D40",
    "potholes": "D40",
}


def normalise_class_name(name: str) -> str | None:
    """Map a source category name onto the unified taxonomy, or None."""
    if name in CLASS_NAME_TO_ID:
        return name
    lowered = name.strip().lower()
    if lowered.upper() in CLASS_NAME_TO_ID:
        return lowered.upper()
    return CLASS_NAME_ALIASES.get(lowered)


def find_annotation_files(raw_dir: str | Path) -> list[Path]:
    """Locate every COCO annotation file under the raw datasets directory.

    Roboflow COCO exports place one ``_annotations.coco.json`` per split
    subfolder (train/valid/test), so we search recursively and treat each
    JSON's parent directory as its image root.
    """
    return sorted(Path(raw_dir).rglob("_annotations.coco.json"))


def merge_datasets(
    raw_dir: str | Path,
    output_dir: str | Path,
    hamming_threshold: int = 10,
) -> dict:
    """Merge all raw COCO datasets into one deduplicated COCO JSON.

    Images are copied into ``{output_dir}/images/`` with sequential names,
    annotations are remapped to the unified class IDs, and near-duplicate
    images (phash Hamming distance <= ``hamming_threshold``) are dropped.
    An annotation whose image was deduplicated away is dropped too — keeping
    a single annotation set per retained image avoids double-counting the
    same physical damage instance.

    Segmentation stays as polygon coordinates ``[[x1, y1, x2, y2, ...]]`` —
    never converted to RLE here (downstream converters expect polygons).
    """
    output_dir = Path(output_dir)
    images_out: list[dict] = []
    annotations_out: list[dict] = []
    categories_out = [
        {"id": v, "name": k, "supercategory": "damage"}
        for k, v in CLASS_NAME_TO_ID.items()
    ]

    seen_hashes: dict[str, int] = {}  # phash str -> retained image_id
    image_id_counter = 0
    ann_id_counter = 0
    n_duplicates = 0
    unmapped_categories: set[str] = set()
    # Audit trail: one row per dropped duplicate, so the dedup rate can be
    # reviewed (scripts/inspect_duplicates.py) instead of trusted blindly.
    dedup_log: list[dict] = []
    kept_source: dict[int, str] = {}  # retained image_id -> source path

    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    annotation_files = find_annotation_files(raw_dir)
    if not annotation_files:
        raise FileNotFoundError(
            f"No _annotations.coco.json found under {raw_dir} — run "
            "`python -m src.data.downloader` first."
        )

    for coco_path in annotation_files:
        ds_dir = coco_path.parent
        with coco_path.open(encoding="utf-8") as f:
            coco = json.load(f)

        # Map this dataset's local category id -> unified id, by NAME.
        local_cat_map: dict[int, int] = {}
        mapping_log = []
        for cat in coco["categories"]:
            unified = normalise_class_name(cat["name"])
            if unified is not None:
                local_cat_map[cat["id"]] = CLASS_NAME_TO_ID[unified]
                mapping_log.append(f"'{cat['name']}' -> {unified}")
            else:
                unmapped_categories.add(cat["name"])
                mapping_log.append(f"'{cat['name']}' -> SKIPPED")
        print(f"[i] {coco_path.parent.name}: categories {{{', '.join(mapping_log)}}}")

        local_img_id_map: dict[int, int] = {}
        for img in coco["images"]:
            img_path = ds_dir / img["file_name"]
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

        print(f"[OK] Merged {coco_path.relative_to(raw_dir)}")

    merged = {
        "info": {"description": "Merged road damage dataset"},
        "categories": categories_out,
        "images": images_out,
        "annotations": annotations_out,
    }

    (output_dir / "annotations").mkdir(parents=True, exist_ok=True)
    with (output_dir / "annotations" / "instances.json").open("w", encoding="utf-8") as f:
        json.dump(merged, f)

    if dedup_log:
        import csv

        log_path = output_dir / "dedup_log.csv"
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dedup_log[0].keys()))
            writer.writeheader()
            writer.writerows(dedup_log)
        print(f"[i] Dedup audit log ({len(dedup_log)} rows) -> {log_path}")

    if unmapped_categories:
        print(f"[!] Skipped categories not in the 10-class taxonomy: {sorted(unmapped_categories)}")
    print(
        f"[OK] Merged {len(images_out)} unique images "
        f"({n_duplicates} near-duplicates removed), "
        f"{len(annotations_out)} annotations -> {output_dir}"
    )
    return merged


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Merge + dedup raw datasets")
    parser.add_argument(
        "--threshold", type=int, default=10,
        help="phash Hamming distance at or below which images count as "
             "duplicates (default 10; lower = stricter, fewer removals)",
    )
    args = parser.parse_args()

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    merge_datasets(
        cfg["paths"]["data_raw"], cfg["paths"]["data_merged"],
        hamming_threshold=args.threshold,
    )
