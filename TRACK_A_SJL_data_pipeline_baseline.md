# Track A — SJL: Data Pipeline + Traditional CV Baseline

> **Depends on**: Day 0 contract only. Nothing in this track waits on Track B, C, or D.
> **Produces**: the real dataset (`data/splits/`) that Tracks B and C repoint to at **CP1**.
> **Runs on stub first?** A5 (baseline CV) runs entirely on the stub — never needs real data.
> A1–A4 work with real Roboflow data from day one since that's this track's whole job.

---

## ✅ Implementation status (updated 2026-07-16 — COMPLETE, CP1 reached)

All Track A code is implemented, unit-tested (67/67 project tests green), and the
pipeline has been **run to completion on the HPC**. Final dataset:

- **Raw**: 20,859 images (uag v2 non-augmented 3,321 · mithun 7,655 · finder 9,883)
- **Merged**: 13,353 unique images, 16,095 annotations (7,506 near-duplicates removed
  at phash Hamming ≤ 5 — threshold chosen by visual review of removed pairs; the
  spec's ≤ 10 wrongly merged distinct scenes)
- **Splits**: train 9,347 / val 2,003 / test 2,003 (exactly 70/15/15, no leakage,
  no disk/JSON mismatches)
- **Class notes for the report**: D0w0 has 1 instance in the entire corpus (results
  cover 9 populated classes); D00+D40 dominate (~60%); D01/D11/D43/D50 are rare
  (16–112 train instances). UAG's plain-English labels were mapped by alias
  (pothole→D40, alligator→D20, lateral→D10, longitudinal→D00; junk class 's' and
  Roboflow placeholder groups skipped).
- **A5 baseline recorded**: traditional CV mAP@0.5 ≈ 0.00 on the real test split
  (`outputs/reports/baseline_metrics.json`) — confirms the report's problem
  statement that classical CV fails on this task.

| Step | File(s) | Status |
|---|---|---|
| A1 download | `src/data/downloader.py` (also `scripts/download_datasets.sh`) | ✅ Implemented — run pending (needs `ROBOFLOW_API_KEY`) |
| A2 merge/dedup | `src/data/merger.py` + `tests/test_merger.py` | ✅ Implemented + tested |
| A3 split | `src/data/splitter.py` + `tests/test_splitter.py` | ✅ Implemented + tested |
| A4 preprocess/augment | `src/data/preprocessor.py`, `src/data/augmentor.py` + `tests/test_preprocessor.py` | ✅ Implemented + tested |
| A5 baseline CV | `src/models/baseline/traditional_cv.py`, `evaluate_baseline()` in `src/evaluation/metrics.py` + `tests/test_traditional_cv.py` | ✅ Implemented + tested |
| Status tooling | `scripts/check_dataset_status.py` | ✅ New — reports download progress + per-split image/class counts |

### How to run the pipeline (in order)

```bash
pip install -r requirements-dev.txt          # one-time env setup (HPC or local)
cp .env.example .env                         # then fill in ROBOFLOW_API_KEY
python -m src.data.downloader                # A1 — downloads 3 datasets + verifies counts
python scripts/check_dataset_status.py       # progress check (safe to re-run anytime)
python -m src.data.merger                    # A2 — merge + phash dedup -> data/merged
python -m src.data.splitter                  # A3 — 70/15/15 split -> data/splits
python -m pytest tests/ -v                   # full verification
```

### Deviations from the original spec (all intentional)

1. **Merger walks every `_annotations.coco.json` recursively** — real Roboflow COCO
   exports place one JSON per split subfolder (train/valid/test), not one per
   dataset root as the spec sketch assumed.
2. **Duplicate images are dropped together with their annotations** (the spec sketch
   remapped a duplicate's annotations onto the retained image, which double-counts
   the same physical damage). `test_merger.py` verifies no surviving pair is within
   Hamming distance 10.
3. **Category-name aliases** (`CLASS_NAME_ALIASES` in `merger.py`) tolerate case
   variants across the three source taxonomies; unknown categories are skipped
   with a warning.
4. **Otsu flood check fixed**: the spec's `binary.sum() / binary.size > 0.5` compared
   a sum of 255s against a pixel count — the implementation divides by 255 so the
   adaptive-threshold fallback triggers only when Otsu genuinely floods the frame.
5. **Splitter pools ultra-rare strata** (dominant classes with < 4 images) into one
   bucket so `StratifiedShuffleSplit` cannot crash on tiny classes.
6. **Augmentor is albumentations 1.x/2.x compatible** (2.x renamed
   `height=`/`width=` to `size=` on `RandomResizedCrop`).
7. **`downloader.verify_download()`** compares on-disk counts to report Table XI
   and is invoked automatically after download.

---

## A1 — Dataset Download

**File**: `src/data/downloader.py`

```python
"""
Downloads all three Roboflow datasets in COCO segmentation format.
Requires ROBOFLOW_API_KEY in environment / .env file.
"""
import os
from roboflow import Roboflow

def download_all(config: dict, api_key: str, output_dir: str):
    rf = Roboflow(api_key=api_key)
    datasets_cfg = [
        ("uag", "workspace_uag", "project_uag", "version_uag"),
        ("mithun", "workspace_mithun", "project_mithun", "version_mithun"),
        ("finder", "workspace_finder", "project_finder", "version_finder"),
    ]
    for name, ws_key, proj_key, ver_key in datasets_cfg:
        ws   = config["dataset"][f"roboflow_{ws_key}"]
        proj = config["dataset"][f"roboflow_{proj_key}"]
        ver  = config["dataset"][f"roboflow_{ver_key}"]
        project = rf.workspace(ws).project(proj)
        version = project.version(ver)
        version.download(
            model_format="coco-segmentation",
            location=os.path.join(output_dir, f"{name}_road_damage"),
            overwrite=False,
        )
        print(f"[✓] Downloaded {name} dataset")

if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open("config.yaml"))
    download_all(cfg, os.environ["ROBOFLOW_API_KEY"], cfg["paths"]["data_raw"])
```

**Expected counts to verify against** (report Table XI): RDD (UAG) 2,821 images · Road Damage (Mithun) 7,655 images (D00 only) · Road Damage Finder 9,883 images (10 classes). Total ≈ 20,359 before dedup.

**Exit check:** `data/raw/{uag,mithun,finder}_road_damage/` each contain `_annotations.coco.json` + an `images/` (or similarly named) folder with counts matching the above.

---

## A2 — Merge & Deduplicate

**File**: `src/data/merger.py`

```python
"""
Merges the three raw Roboflow datasets into a single deduplicated COCO JSON,
normalising class IDs to the unified 10-class taxonomy by category name.
"""
import json
import shutil
from pathlib import Path
import imagehash
from PIL import Image

CLASS_NAME_TO_ID = {
    "D00": 0, "D01": 1, "D0w0": 2, "D10": 3, "D11": 4,
    "D20": 5, "D40": 6, "D43": 7, "D44": 8, "D50": 9,
}

def merge_datasets(raw_dir: str, output_dir: str, hamming_threshold: int = 10):
    images_out, annotations_out = [], []
    categories_out = [{"id": v, "name": k, "supercategory": "damage"} for k, v in CLASS_NAME_TO_ID.items()]

    seen_hashes = {}   # phash str -> new image_id
    image_id_counter = 0
    ann_id_counter = 0

    Path(output_dir, "images").mkdir(parents=True, exist_ok=True)

    for ds_dir in sorted(Path(raw_dir).iterdir()):
        if not ds_dir.is_dir():
            continue
        coco_path = ds_dir / "_annotations.coco.json"
        if not coco_path.exists():
            continue
        with open(coco_path) as f:
            coco = json.load(f)

        # Map this dataset's local category id -> unified id, by category NAME (not index)
        local_cat_map = {
            cat["id"]: CLASS_NAME_TO_ID[cat["name"]]
            for cat in coco["categories"] if cat["name"] in CLASS_NAME_TO_ID
        }

        local_img_id_map = {}
        for img in coco["images"]:
            img_path = ds_dir / img["file_name"]
            if not img_path.exists():
                continue
            phash = str(imagehash.phash(Image.open(img_path)))

            duplicate_of = None
            for existing_hash, existing_id in seen_hashes.items():
                dist = imagehash.hex_to_hash(phash) - imagehash.hex_to_hash(existing_hash)
                if dist <= hamming_threshold:
                    duplicate_of = existing_id
                    break

            if duplicate_of is not None:
                local_img_id_map[img["id"]] = duplicate_of
                continue

            new_id = image_id_counter
            image_id_counter += 1
            seen_hashes[phash] = new_id
            local_img_id_map[img["id"]] = new_id

            new_filename = f"img_{new_id:06d}{img_path.suffix}"
            shutil.copy(img_path, Path(output_dir) / "images" / new_filename)
            images_out.append({"id": new_id, "file_name": new_filename,
                                "width": img["width"], "height": img["height"]})

        for ann in coco["annotations"]:
            if ann["image_id"] not in local_img_id_map or ann["category_id"] not in local_cat_map:
                continue
            annotations_out.append({
                "id": ann_id_counter,
                "image_id": local_img_id_map[ann["image_id"]],
                "category_id": local_cat_map[ann["category_id"]],
                "segmentation": ann["segmentation"],
                "bbox": ann["bbox"], "area": ann["area"], "iscrowd": 0,
            })
            ann_id_counter += 1

    merged = {"info": {"description": "Merged road damage dataset"},
              "categories": categories_out, "images": images_out, "annotations": annotations_out}

    Path(output_dir, "annotations").mkdir(parents=True, exist_ok=True)
    with open(Path(output_dir) / "annotations" / "instances.json", "w") as f:
        json.dump(merged, f)

    print(f"[✓] Merged {len(images_out)} unique images (dedup removed "
          f"{image_id_counter - len(images_out) if image_id_counter else 0} not applicable — "
          f"see raw counts), {len(annotations_out)} annotations")
    return merged
```

**Important**: `segmentation` stays as polygon coordinates `[[x1,y1,x2,y2,...]]` — do not convert to RLE here.

**Exit check:** `data/merged/annotations/instances.json` is valid COCO JSON; `test_merger.py` confirms no duplicate phash pair with Hamming distance ≤ 10 survives, and class IDs match `config.yaml → classes` exactly.

---

## A3 — Stratified Train/Val/Test Split

**File**: `src/data/splitter.py`

```python
"""
Stratified 70/15/15 split by each image's dominant class (most-annotated
class in that image), seed=42.
"""
import json
import shutil
from pathlib import Path
from collections import Counter
from sklearn.model_selection import StratifiedShuffleSplit

def get_dominant_class(annotations_for_image):
    counts = Counter(a["category_id"] for a in annotations_for_image)
    return counts.most_common(1)[0][0] if counts else -1

def split_dataset(merged_coco_path: str, images_dir: str, output_dir: str,
                   train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    with open(merged_coco_path) as f:
        coco = json.load(f)

    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    image_ids = [img["id"] for img in coco["images"]]
    dominant_classes = [get_dominant_class(anns_by_image.get(iid, [])) for iid in image_ids]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
    train_idx, rest_idx = next(sss1.split(image_ids, dominant_classes))

    rest_ids = [image_ids[i] for i in rest_idx]
    rest_classes = [dominant_classes[i] for i in rest_idx]

    relative_test_size = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_size, random_state=seed)
    val_idx, test_idx = next(sss2.split(rest_ids, rest_classes))

    splits = {
        "train": [image_ids[i] for i in train_idx],
        "val":   [rest_ids[i] for i in val_idx],
        "test":  [rest_ids[i] for i in test_idx],
    }

    images_by_id = {img["id"]: img for img in coco["images"]}

    for split_name, ids in splits.items():
        split_dir = Path(output_dir) / split_name
        (split_dir / "images").mkdir(parents=True, exist_ok=True)

        split_images, split_anns = [], []
        for iid in ids:
            img = images_by_id[iid]
            split_images.append(img)
            shutil.copy(Path(images_dir) / img["file_name"], split_dir / "images" / img["file_name"])
            split_anns.extend(anns_by_image.get(iid, []))

        split_coco = {"info": coco["info"], "categories": coco["categories"],
                      "images": split_images, "annotations": split_anns}
        with open(split_dir / "annotations.json", "w") as f:
            json.dump(split_coco, f)

        class_dist = Counter(a["category_id"] for a in split_anns)
        print(f"[{split_name}] {len(split_images)} images, class dist: {dict(class_dist)}")

    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert len(all_ids) == len(set(all_ids)), "Image leakage detected across splits!"
    print("[✓] No image_id appears in more than one split")
    return splits
```

**Exit check:** `test_splitter.py` — no image_id in more than one split; class distribution within ±5% across splits (per report Table XII).

---

## A4 — Preprocessing & Augmentation

**Build and unit-test against `data/stub/` first — same code path works once repointed to real split at CP1.**

**File**: `src/data/preprocessor.py`

```python
import cv2
import numpy as np

def is_blurry(frame: np.ndarray, threshold: int = 100) -> bool:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(grey, cv2.CV_64F).var() < threshold

def letterbox_resize(frame: np.ndarray, target: int = 640) -> np.ndarray:
    """Resize with aspect-ratio-preserving padding (grey letterbox)."""
    h, w = frame.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    pad_top  = (target - new_h) // 2
    pad_left = (target - new_w) // 2
    canvas[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized
    return canvas

def normalise(frame: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    return (rgb - mean) / std
```

**File**: `src/data/augmentor.py`

```python
import albumentations as A

def get_train_transform(input_size: int = 640):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.RandomResizedCrop(height=input_size, width=input_size, scale=(0.5, 1.0), p=0.3),
        # Mosaic handled natively by the Ultralytics YOLOv11 trainer (Track B);
        # implement manually only if Mask R-CNN's DatasetMapper (Track C) needs it.
    ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']))
```

**Exit check:** `test_preprocessor.py` — `is_blurry()` true on a synthetic blurry frame; `letterbox_resize()` always outputs 640×640; `normalise()` output mean ≈ 0.

---

## A5 — Traditional CV Baseline (fully stub-only, zero dependency on real data or deep models)

**File**: `src/models/baseline/traditional_cv.py`

```python
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List

@dataclass
class TraditionalDetection:
    bbox: tuple
    class_name: str
    aspect_ratio: float
    area: int

def detect(frame_bgr: np.ndarray, config: dict) -> List[TraditionalDetection]:
    cfg = config["traditional_cv"]

    grey  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(grey, (cfg["gaussian_kernel"],) * 2, 0)

    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if binary.sum() / binary.size > 0.5:
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, cfg["otsu_fallback_block_size"], 2)

    median  = np.median(blur)
    low_t   = int(max(0, cfg["canny_low_ratio"]  * median))
    high_t  = int(min(255, cfg["canny_high_ratio"] * median))
    edges   = cv2.Canny(blur, low_t, high_t)

    kernel  = np.ones((cfg["morph_kernel"],) * 2, np.uint8)
    closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)

    detections = []
    for i in range(1, n_labels):
        x, y, w, h, area = stats[i]
        if area < 200:
            continue
        ar = w / max(h, 1)
        if ar > cfg["min_crack_aspect_ratio"] and area < cfg["max_crack_area"]:
            cls = "crack"
        elif ar < cfg["max_pothole_aspect_ratio"] and area > cfg["min_pothole_area"]:
            cls = "pothole"
        else:
            continue
        detections.append(TraditionalDetection(bbox=(x, y, w, h), class_name=cls,
                                                  aspect_ratio=ar, area=int(area)))
    return detections
```

**Evaluation wrapper** — file: `src/evaluation/metrics.py` (baseline path only; Track D owns the deep-model evaluation path in the same file later — coordinate the file so both sections coexist without merge conflicts, e.g. `# === Track A: baseline ===` / `# === Track D: model eval ===` section comments)

```python
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_baseline(test_split_dir: str, gt_json: str, config: dict) -> dict:
    import cv2
    coco_gt = COCO(gt_json)
    coco_dt_list = []
    for img_info in coco_gt.loadImgs(coco_gt.getImgIds()):
        frame = cv2.imread(f"{test_split_dir}/images/{img_info['file_name']}")
        dets = detect(frame, config)
        for det in dets:
            coco_dt_list.append({
                "image_id": img_info["id"],
                "category_id": 6 if det.class_name == "pothole" else 0,  # crude class map
                "bbox": list(det.bbox),
                "score": 1.0,
            })
    if not coco_dt_list:
        return {"note": "no detections — baseline likely too conservative on this test set"}
    coco_dt = coco_gt.loadRes(coco_dt_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
    return {"mAP_50": coco_eval.stats[1], "mAP_50_95": coco_eval.stats[0]}
```

**Exit check:** `test_traditional_cv.py` — synthetic dark stripe on grey frame yields ≥1 crack detection; blank frame yields zero detections. Baseline mAP recorded (expected to be clearly worse than both deep models — confirms the report's problem statement).

---

## Track A summary checklist

- [x] A1: 3 raw datasets downloaded, counts verified (20,859 images)
- [x] A2: merged COCO JSON, dedup verified (Hamming ≤ 5, visually reviewed), class IDs normalised
- [x] A3: 70/15/15 split, no leakage, stratified class balance
- [x] A4: preprocessing + augmentation tested
- [x] A5: baseline CV evaluated on real test split — mAP@0.5 ≈ 0.00, recorded in `outputs/reports/baseline_metrics.json`
- [x] **CP1 trigger**: `config.yaml → paths.data_splits` = `data/splits` (already correct) — notify Tracks B and C
