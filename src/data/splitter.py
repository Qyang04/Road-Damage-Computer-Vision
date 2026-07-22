"""Create stratified train, validation, and test splits.

Track A3. Stratified 70/15/15 split by each image's dominant class (the
most-annotated class in that image), seed=42.

Usage:
    python -m src.data.splitter
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedShuffleSplit

# StratifiedShuffleSplit needs >= 2 members per stratum in BOTH of the two
# chained splits: a stratum of 7 leaves >= 2 members in the 30% remainder,
# which the val/test split can still halve. Images whose dominant class is
# rarer than this are pooled into one stratum (or folded into the largest
# stratum if even the pool is too small).
MIN_STRATUM_SIZE = 7


def get_dominant_class(annotations_for_image: list[dict]) -> int:
    """Return the most-annotated category_id in an image, or -1 if none."""
    counts = Counter(a["category_id"] for a in annotations_for_image)
    return counts.most_common(1)[0][0] if counts else -1


def split_dataset(
    merged_coco_path: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Split a merged COCO dataset into train/val/test folders.

    Writes ``{output_dir}/{split}/images/`` and
    ``{output_dir}/{split}/annotations.json`` for each split, and asserts
    that no image_id appears in more than one split.
    """
    with open(merged_coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    image_ids = [img["id"] for img in coco["images"]]
    dominant_classes = [
        get_dominant_class(anns_by_image.get(iid, [])) for iid in image_ids
    ]

    # Pool ultra-rare strata so stratification cannot fail on tiny classes.
    stratum_counts = Counter(dominant_classes)
    strata = [
        c if stratum_counts[c] >= MIN_STRATUM_SIZE else -999
        for c in dominant_classes
    ]
    pooled_counts = Counter(strata)
    if 0 < pooled_counts.get(-999, 0) < MIN_STRATUM_SIZE:
        # Even the pooled rare bucket is too small to survive both chained
        # splits (e.g. a single image of an otherwise-absent class) — fold
        # it into the largest stratum rather than crash.
        largest = max(
            (s for s in pooled_counts if s != -999), key=pooled_counts.get
        )
        strata = [largest if s == -999 else s for s in strata]

    sss1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
    )
    train_idx, rest_idx = next(sss1.split(image_ids, strata))

    rest_ids = [image_ids[i] for i in rest_idx]
    rest_strata = [strata[i] for i in rest_idx]

    relative_test_size = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=relative_test_size, random_state=seed
    )
    val_idx, test_idx = next(sss2.split(rest_ids, rest_strata))

    splits = {
        "train": [image_ids[i] for i in train_idx],
        "val": [rest_ids[i] for i in val_idx],
        "test": [rest_ids[i] for i in test_idx],
    }

    images_by_id = {img["id"]: img for img in coco["images"]}

    for split_name, ids in splits.items():
        split_dir = Path(output_dir) / split_name
        # Clear stale output from previous runs: merged image IDs shift
        # between merger runs, so old copies would otherwise accumulate
        # beside the new ones as unlabeled orphans.
        if split_dir.exists():
            shutil.rmtree(split_dir)
        (split_dir / "images").mkdir(parents=True, exist_ok=True)

        split_images, split_anns = [], []
        for iid in ids:
            img = images_by_id[iid]
            split_images.append(img)
            shutil.copy(
                Path(images_dir) / img["file_name"],
                split_dir / "images" / img["file_name"],
            )
            split_anns.extend(anns_by_image.get(iid, []))

        split_coco = {
            "info": coco["info"],
            "categories": coco["categories"],
            "images": split_images,
            "annotations": split_anns,
        }
        with (split_dir / "annotations.json").open("w", encoding="utf-8") as f:
            json.dump(split_coco, f)

        class_dist = Counter(a["category_id"] for a in split_anns)
        print(
            f"[{split_name}] {len(split_images)} images, "
            f"class dist: {dict(sorted(class_dist.items()))}"
        )

    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert len(all_ids) == len(set(all_ids)), "Image leakage detected across splits!"
    print("[OK] No image_id appears in more than one split")
    return splits


if __name__ == "__main__":
    import yaml

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    merged = Path(cfg["paths"]["data_filtered"])
    split_dataset(
        merged_coco_path=merged / "annotations" / "instances.json",
        images_dir=merged / "images",
        output_dir=cfg["paths"]["data_splits"],
        train_ratio=cfg["dataset"]["train_ratio"],
        val_ratio=cfg["dataset"]["val_ratio"],
        test_ratio=cfg["dataset"]["test_ratio"],
        seed=cfg["dataset"]["random_seed"],
    )
