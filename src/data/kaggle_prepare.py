"""Prepare the Kaggle Rome/Sacrofano road damage dataset.

Track A1/A2 (post-pivot). This dataset ships COCO annotations
(``annotations_coco.json``) with bbox only — no ``segmentation`` field —
so for instance segmentation we pull the 4-point quadrilateral polygons
from ``labels/*.txt`` (normalized ``class_id x1 y1 x2 y2 x3 y3 x4 y4``,
one file per image) and attach them as each annotation's COCO
``segmentation``. We then drop the Crack class entirely (out of scope
for this project) and remap the remaining two classes onto consecutive
ids.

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


def _load_polygon_labels(
    labels_path: Path, width: float, height: float
) -> dict[int, list[list[float]]]:
    """Parse one ``labels/*.txt`` file into ``{class_id: [pixel_poly, ...]}``.

    Preserves the file's line order per class, which is what
    ``_attach_segmentation_polygons`` uses to pair polygons with COCO
    annotations (the two formats derive from the same source polygons,
    but not necessarily under one global shared id).
    """
    if not labels_path.exists():
        return {}
    by_class: dict[int, list[list[float]]] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        class_id = int(parts[0])
        coords = [float(v) for v in parts[1:]]
        if len(coords) != 8:
            continue
        pixel_coords: list[float] = []
        for i in range(0, 8, 2):
            pixel_coords.append(coords[i] * width)
            pixel_coords.append(coords[i + 1] * height)
        by_class.setdefault(class_id, []).append(pixel_coords)
    return by_class


def _attach_segmentation_polygons(coco: dict, raw_labels_dir: Path) -> int:
    """Attach a 4-point segmentation polygon to every annotation, in place.

    Matches each COCO annotation to a line in the corresponding
    ``labels/{image_stem}.txt`` by (image, category_id), in file order —
    annotations and label lines for the same image/class were generated
    from the same source list, so position within that (image, class)
    group lines up even though there's no shared object id between the
    two formats. Returns the count of annotations left with no polygon
    (missing labels file, or fewer label lines than annotations for that
    image/class) so the caller can report it.
    """
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    images_by_id = {img["id"]: img for img in coco["images"]}
    n_missing = 0
    for image_id, anns in anns_by_image.items():
        img = images_by_id[image_id]
        labels_path = raw_labels_dir / f"{Path(img['file_name']).stem}.txt"
        polys_by_class = _load_polygon_labels(labels_path, img["width"], img["height"])

        anns_by_class: dict[int, list[dict]] = {}
        for ann in anns:
            anns_by_class.setdefault(ann["category_id"], []).append(ann)

        for category_id, class_anns in anns_by_class.items():
            polys = polys_by_class.get(category_id, [])
            for ann, poly in zip(class_anns, polys):
                ann["segmentation"] = [poly]
            if len(polys) < len(class_anns):
                n_missing += len(class_anns) - len(polys)
    return n_missing


def remove_crack_class(
    raw_coco_path: str | Path,
    raw_images_dir: str | Path,
    output_dir: str | Path,
    raw_labels_dir: str | Path | None = None,
) -> dict:
    """Drop Crack annotations and remap the remaining classes to 0..N-1.

    If ``raw_labels_dir`` is given, attaches a segmentation polygon to
    every surviving annotation from the matching ``labels/*.txt``
    quadrilateral file before filtering — required for instance
    segmentation, since ``annotations_coco.json`` alone carries bbox
    only. Copies every image (including ones that end up with zero
    annotations after filtering — they're still valid background/other-
    class images) into ``{output_dir}/images/`` and writes the filtered
    COCO JSON to ``{output_dir}/annotations/instances.json``.
    """
    output_dir = Path(output_dir)
    raw_images_dir = Path(raw_images_dir)

    with open(raw_coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    n_no_segmentation = 0
    if raw_labels_dir is not None:
        n_no_segmentation = _attach_segmentation_polygons(coco, Path(raw_labels_dir))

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
    if raw_labels_dir is not None:
        n_with_seg = sum(1 for a in filtered_annotations if a.get("segmentation"))
        print(
            f"[OK] Attached segmentation polygons from {raw_labels_dir} to "
            f"{n_with_seg}/{len(filtered_annotations)} surviving annotations"
        )
        if n_no_segmentation:
            print(
                f"[!] {n_no_segmentation} annotations (across all classes, incl. "
                "Crack) had no matching polygon line — missing/short labels/*.txt "
                "file for that image. Check labels/ coverage before training."
            )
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
        output_dir=cfg["paths"]["data_kaggle_prepared"],
        raw_labels_dir=raw_dir / "labels",
    )
