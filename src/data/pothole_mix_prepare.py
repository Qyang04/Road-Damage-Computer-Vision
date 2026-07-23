"""Prepare the manually-classified Pothole-Mix dataset for merging.

Track A2 (third source). Pothole-Mix ships pixel-level semantic masks
(one raster mask per image, no per-instance separation, no class label)
rather than COCO polygons — and its images originally live in one flat
pool with no per-class split. That per-image classification step was
done manually (each image sorted by hand into a class folder in Google
Drive, see COLAB_SETUP_GUIDE.md), which this script assumes is already
done. What's left, and what this module does, is the deterministic part:
for each class folder's ``Images/`` + ``Masks/`` pair, extract connected
foreground blobs from the mask via contour-finding and emit them as COCO
polygon annotations under that folder's class — no classification
guesswork, just mask-to-polygon conversion.

Usage:
    python -m src.data.pothole_mix_prepare
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

# Maps each manually-sorted Drive folder name to its canonical class
# name in config.yaml's `classes` taxonomy. Update this if folders are
# renamed on Drive, or if more classes are manually split out later.
CLASS_FOLDER_MAP = {
    "Aligator crack": "Alligator Crack",
    "Longitudinal crack": "Longitudinal Crack",
    "Transverse crack": "Transverse Crack",
    "Potholes": "Pothole",
}


def _extract_polygons_from_mask(
    mask_bgr: np.ndarray,
    min_area: float = 64.0,
    merge_gap_px: int = 7,
) -> list[dict]:
    """Extract one polygon per foreground blob in a semantic mask.

    The mask's own most-common pixel colour is treated as background
    (works whether the mask is red-on-black, white-on-black, etc. —
    Pothole-Mix's own masks use varying foreground colours per
    sub-dataset). Some cracks are annotated as a sparse scatter of
    specks a few pixels apart rather than one solid stroke — genuinely
    one crack, not noise (confirmed against real Pothole-Mix masks, not
    assumed) — which plain contour-tracing would otherwise split into
    many tiny separate contours, most of them dropped by ``min_area``.
    Dilating by a ``merge_gap_px``-px kernel before contour-tracing
    bridges gaps up to about that many pixels into one blob; genuinely
    separate damage regions (e.g. two different cracks elsewhere in the
    same image) sit far enough apart in pixel terms not to be fused by a
    kernel this small. Note this is dilation alone, not a full
    open/close (which would erode back down to the original pixels and
    undo the bridge for features this thin) — the polygon is therefore
    the dilated boundary, slightly larger than the raw pixels, which is
    an acceptable/expected tradeoff for a sparse annotation that likely
    understates the crack's true width anyway. Blobs below ``min_area``
    (px^2), post-dilation, are dropped as remaining rasterisation noise.
    Holes inside a blob are not represented (``RETR_EXTERNAL``) — road
    damage masks in this dataset are solid regions, not annuli.
    """
    flat = mask_bgr.reshape(-1, mask_bgr.shape[-1])
    colours, counts = np.unique(flat, axis=0, return_counts=True)
    background_colour = colours[np.argmax(counts)]
    foreground = (np.any(mask_bgr != background_colour, axis=-1).astype(np.uint8)) * 255

    if merge_gap_px > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge_gap_px, merge_gap_px))
        foreground = cv2.dilate(foreground, kernel)

    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        flat_poly = points.astype(float).flatten().tolist()
        if len(flat_poly) < 6:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        polygons.append({
            "segmentation": flat_poly,
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(area),
        })
    return polygons


def _foreground_pixel_count(mask_bgr: np.ndarray) -> int:
    """Count raw foreground pixels, pre-closing — used only as a diagnostic
    to gauge how much of a mask's damage area survived conversion."""
    flat = mask_bgr.reshape(-1, mask_bgr.shape[-1])
    colours, counts = np.unique(flat, axis=0, return_counts=True)
    background_colour = colours[np.argmax(counts)]
    return int(np.count_nonzero(np.any(mask_bgr != background_colour, axis=-1)))


def prepare_pothole_mix_dataset(
    source_root: str | Path,
    output_dir: str | Path,
    class_folder_map: dict[str, str] | None = None,
    min_area: float = 64.0,
) -> dict:
    """Convert manually-sorted Pothole-Mix class folders into one COCO JSON.

    ``source_root`` is the Drive-synced root containing one subfolder
    per ``class_folder_map`` key, each with its own ``Images/`` and
    ``Masks/`` subfolders (matched by filename stem). Every image is
    copied into ``{output_dir}/images/`` with a class-prefixed name
    (source folders can and do reuse filenames like ``0001.png``, so a
    flat copy without prefixing would silently overwrite images across
    classes). Images with no matching mask, or whose mask yields no
    foreground blob above ``min_area``, are skipped and counted.
    """
    class_folder_map = class_folder_map or CLASS_FOLDER_MAP
    source_root = Path(source_root)
    output_dir = Path(output_dir)
    images_out_dir = output_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)

    category_ids: dict[str, int] = {}
    images_out: list[dict] = []
    annotations_out: list[dict] = []
    image_id = 0
    ann_id = 0
    n_no_mask = 0
    n_no_polygon = 0
    n_low_coverage = 0
    low_coverage_examples: list[str] = []

    for folder_name, class_name in class_folder_map.items():
        class_dir = source_root / folder_name
        images_dir = class_dir / "Images"
        masks_dir = class_dir / "Masks"
        if not images_dir.exists():
            print(f"[!] {images_dir} does not exist — skipping {folder_name}")
            continue

        if class_name not in category_ids:
            category_ids[class_name] = len(category_ids)
        category_id = category_ids[class_name]

        folder_prefix = folder_name.lower().replace(" ", "_")
        n_kept = 0
        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file():
                continue
            mask_candidates = list(masks_dir.glob(image_path.stem + ".*"))
            if not mask_candidates:
                n_no_mask += 1
                continue

            image = cv2.imread(str(image_path))
            mask = cv2.imread(str(mask_candidates[0]))
            if image is None or mask is None:
                n_no_mask += 1
                continue

            height, width = image.shape[:2]
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

            polygons = _extract_polygons_from_mask(mask, min_area=min_area)
            if not polygons:
                n_no_polygon += 1
                continue

            raw_pixels = _foreground_pixel_count(mask)
            converted_area = sum(poly["area"] for poly in polygons)
            if raw_pixels > 0 and converted_area / raw_pixels < 0.5:
                n_low_coverage += 1
                if len(low_coverage_examples) < 10:
                    low_coverage_examples.append(image_path.name)

            new_filename = f"potholemix_{folder_prefix}_{image_id:06d}{image_path.suffix.lower()}"
            shutil.copy(image_path, images_out_dir / new_filename)
            images_out.append({
                "id": image_id,
                "file_name": new_filename,
                "width": width,
                "height": height,
            })
            for poly in polygons:
                annotations_out.append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "segmentation": [poly["segmentation"]],
                    "bbox": poly["bbox"],
                    "area": poly["area"],
                    "iscrowd": 0,
                })
                ann_id += 1
            image_id += 1
            n_kept += 1

        print(f"[OK] {folder_name} -> {class_name}: {n_kept} image(s) converted")

    categories_out = [
        {"id": cat_id, "name": name, "supercategory": "damage"}
        for name, cat_id in category_ids.items()
    ]
    merged = {
        "info": {"description": "Pothole-Mix (manually classified) prepared dataset"},
        "categories": categories_out,
        "images": images_out,
        "annotations": annotations_out,
    }

    (output_dir / "annotations").mkdir(parents=True, exist_ok=True)
    with (output_dir / "annotations" / "instances.json").open("w", encoding="utf-8") as f:
        json.dump(merged, f)

    print(
        f"[OK] {len(images_out)} images, {len(annotations_out)} annotations "
        f"across {len(categories_out)} classes -> {output_dir}"
    )
    if n_no_mask:
        print(f"[!] Skipped {n_no_mask} image(s) with no matching/readable mask")
    if n_no_polygon:
        print(f"[!] Skipped {n_no_polygon} image(s) whose mask had no blob >= {min_area}px^2")
    if n_low_coverage:
        print(
            f"[!] {n_low_coverage} image(s) kept less than 50% of their raw mask "
            f"pixel area after closing+contour conversion (fragmented/sparse "
            f"masks lose the most) — spot-check these: {low_coverage_examples}"
        )
    return merged


if __name__ == "__main__":
    import yaml

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prepare_pothole_mix_dataset(
        source_root=Path(cfg["paths"]["data_raw"]) / "pothole_mix",
        output_dir=cfg["paths"]["data_pothole_mix_prepared"],
    )
