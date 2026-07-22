"""Prepare the Kaggle Rome/Sacrofano road damage dataset.

Track A1/A2 (post-pivot). This dataset arrives already merged and
deduplicated from a single source, in COCO format
(``annotations_coco.json``) with three classes: Pothole, Crack, Manhole.
We drop the Crack class entirely (out of scope for this project) and
remap the remaining two classes onto consecutive ids.

Usage:
    python -m src.data.kaggle_prepare
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

# Category names are matched case-insensitively; the dataset's own id
# numbering (0 Pothole, 1 Crack, 2 Manhole) is not relied upon in case a
# re-export ever reorders them.
DROP_CATEGORY_NAMES = {"crack"}


def remove_crack_class(
    raw_coco_path: str | Path,
    raw_images_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    """Drop Crack annotations and remap the remaining classes to 0..N-1.

    Copies every image (including ones that end up with zero annotations
    after filtering — they're still valid background/other-class images)
    into ``{output_dir}/images/`` and writes the filtered COCO JSON to
    ``{output_dir}/annotations/instances.json``.
    """
    output_dir = Path(output_dir)
    raw_images_dir = Path(raw_images_dir)

    with open(raw_coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    kept_categories = [
        c for c in coco["categories"] if c["name"].strip().lower() not in DROP_CATEGORY_NAMES
    ]
    dropped_categories = [
        c for c in coco["categories"] if c["name"].strip().lower() in DROP_CATEGORY_NAMES
    ]
    if not dropped_categories:
        print(
            f"[!] No category named {DROP_CATEGORY_NAMES} found in "
            f"{[c['name'] for c in coco['categories']]} — nothing dropped."
        )

    # Remap old category id -> new consecutive id, preserving relative order.
    old_to_new_cat_id = {
        c["id"]: new_id for new_id, c in enumerate(kept_categories)
    }
    new_categories = [
        {"id": new_id, "name": c["name"], "supercategory": c.get("supercategory", "damage")}
        for new_id, c in enumerate(kept_categories)
    ]

    n_crack_annotations = sum(
        1 for a in coco["annotations"] if a["category_id"] not in old_to_new_cat_id
    )
    filtered_annotations = []
    for ann in coco["annotations"]:
        if ann["category_id"] not in old_to_new_cat_id:
            continue
        new_ann = dict(ann)
        new_ann["category_id"] = old_to_new_cat_id[ann["category_id"]]
        filtered_annotations.append(new_ann)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "annotations").mkdir(exist_ok=True)

    n_copied = 0
    n_missing = 0
    for img in coco["images"]:
        src = raw_images_dir / img["file_name"]
        dst = output_dir / "images" / img["file_name"]
        if not src.exists():
            n_missing += 1
            continue
        shutil.copy(src, dst)
        n_copied += 1

    remaining_image_ids_with_ann = {a["image_id"] for a in filtered_annotations}
    n_background = sum(
        1 for img in coco["images"] if img["id"] not in remaining_image_ids_with_ann
    )

    filtered = {
        "info": coco.get("info", {"description": "Road damage dataset (Crack class removed)"}),
        "categories": new_categories,
        "images": coco["images"],
        "annotations": filtered_annotations,
    }
    with (output_dir / "annotations" / "instances.json").open("w", encoding="utf-8") as f:
        json.dump(filtered, f)

    print(f"[OK] Categories kept: {[c['name'] for c in new_categories]}")
    print(f"[OK] Removed {n_crack_annotations} Crack annotations")
    print(
        f"[OK] Copied {n_copied} images ({n_missing} missing on disk) -> "
        f"{output_dir / 'images'}"
    )
    print(
        f"[i] {n_background} images now have zero annotations "
        "(kept as background/negative samples, not deleted)"
    )
    print(
        f"[OK] {len(filtered_annotations)} annotations across "
        f"{len(new_categories)} classes -> {output_dir / 'annotations' / 'instances.json'}"
    )
    return filtered


if __name__ == "__main__":
    import yaml

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["paths"]["data_raw"]) / "kaggle_road_damage"
    remove_crack_class(
        raw_coco_path=raw_dir / "annotations_coco.json",
        raw_images_dir=raw_dir / "images",
        output_dir=cfg["paths"]["data_filtered"],
    )
