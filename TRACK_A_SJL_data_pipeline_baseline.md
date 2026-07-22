# Track A — SJL: Data Pipeline + Traditional CV Baseline

> **Depends on**: Day 0 contract only. Nothing in this track waits on Track B, C, or D.
> **Produces**: the real dataset (`data/splits/`) that Tracks B and C repoint to at **CP1**.
> **Runs on stub first?** A5 (baseline CV) runs entirely on the stub — never needs real data.

---

## ⚠️ Update (2026-07-22): merging in a second dataset, RDD Dataset 11

The single-Kaggle-source dataset above reached CP1, but the project
wants Alligator Crack and Patch as real trainable/testable/evaluable
classes too, which Kaggle doesn't have. **RDD Dataset 11** (Roboflow,
workspace "YOLO", 616 images, classes Pothole/Alligator Crack/Patch) is
merged in alongside Kaggle. `Pothole` from both sources is matched by
name and collapsed into one class — not double-counted as two — while
`Manhole` (Kaggle-only) and `Alligator Crack`/`Patch` (RDD-only) stay
distinct. Final taxonomy: `{0: Pothole, 1: Manhole, 2: Alligator Crack,
3: Patch}`.

New/changed code:

- `src/data/merge_sources.py` (new) — takes any number of per-source
  `(coco_path, images_dir)` pairs, matches categories across sources by
  a normalized name key (lowercased, hyphens/underscores collapsed to
  spaces — so `"alligator-crack"` matches `"Alligator Crack"`), and
  writes one unified COCO dataset. Also deduplicates near-identical
  images **across** sources via perceptual hashing (phash, same
  approach the original 3-Roboflow pipeline used, reinstated now that
  multiple sources exist again) — an audit log (`dedup_log.csv`) and
  `scripts/inspect_duplicates.py` (also reinstated) let this be
  reviewed rather than trusted blindly.
- `config.yaml`: `classes` is now the 4-class taxonomy.
  `paths.data_filtered` is renamed `paths.data_kaggle_prepared`
  (`data/prepared/kaggle`) — Kaggle's Crack-removal output is now an
  *intermediate* stage, not the final one. New `paths.data_merged`
  (`data/merged`) is the final pre-split output; `splitter.py`'s
  `__main__` reads from there now instead of `data_filtered`.
- `scripts/prepare_dataset.sh` now runs `kaggle_prepare` ->
  `merge_sources` -> dedup review -> `splitter` -> `coco_to_yolo`.
- RDD's raw export ships **real segmentation polygons natively**
  (Roboflow's COCO Segmentation format) — no bbox-only workaround
  needed for this source, unlike Kaggle.
- Per the user's explicit request, dedup review images
  (`outputs/dedup_review/`) are also synced to Google Drive (Colab
  Cell 8), not just left on the ephemeral Colab local disk, so they can
  be reviewed from the Drive web UI directly.
- **Gap found and closed**: `src/data/coco_to_yolo.py`'s YOLO-seg
  conversion (`coco_to_yolo_seg` — writes real polygon labels, not
  bboxes) was only ever wired up for the stub dataset
  (`prepare_yolo_stub_dataset`). `src/models/yolov11/training_cli.py`'s
  real mode expected `data/splits/dataset.yaml` to already exist, but
  nothing generated it for the real split — a real risk of Track B
  training detection-only by accident, or failing outright. Added
  `prepare_yolo_real_dataset()` (writes each split's sibling `labels/`
  folder + `data/splits/dataset.yaml` without touching/copying the
  already-split images), wired into `prepare_dataset.sh` as a new A3b
  step, with test coverage in `tests/test_coco_to_yolo.py`.

See `COLAB_SETUP_GUIDE.md` for the updated Drive folder layout and
Colab cells (RDD download instructions, updated pipeline cell, dedup
review cell, updated Drive-sync cell).

## ✅ CP1 reached on the merged 4-class dataset (2026-07-22, run in Google Colab)

`bash scripts/prepare_dataset.sh --full` completed cleanly against both
real sources on Google Drive (Kaggle + RDD Dataset 11 v2):

- **Raw**: Kaggle 2,009 images (pothole 1,261 / crack 2,519 / manhole
  957); RDD 616 images (pothole 1,288 / alligator-crack 721 / patch 436
  / road-81nj 0 — an unused placeholder category, correctly skipped).
- **Merged**: 2,503 unique images (122 cross-source near-duplicates
  removed, Hamming distance 0-4 — all within the safe range, none at
  the high end that would suggest false-positive merges), 4,519
  annotations across the 4-class taxonomy:
  Pothole 2,475 · Manhole 887 · Alligator Crack 721 · Patch 436.
- **Splits**: train 1,752 / val 375 / test 376 — exact 70.0% / 15.0% /
  15.0%, no leakage, no disk/JSON mismatches. Per-class train/val/test:
  Pothole 1,728/353/394 · Manhole 629/139/119 · Alligator Crack
  484/117/120 · Patch 307/62/67 (all sum correctly back to the merged
  per-class totals).
- **YOLO-seg conversion**: `data/splits/dataset.yaml` + per-split
  `labels/` written; 12 polygon points (6/4/2 across train/val/test)
  needed clamping for being a fraction of a pixel outside image bounds
  (RDD export rounding noise) — handled automatically, not fatal.
- **CP1 trigger**: `config.yaml -> paths.data_splits` = `data/splits`,
  `classes` = the 4-class taxonomy. Tracks B and C can point at
  `data/splits/` (Track B also has `dataset.yaml` + YOLO-seg labels
  ready; Track C reads `data/splits/*/annotations.json` — COCO, with
  segmentation — directly).

Dedup review confirmed (2026-07-22): all 24 sampled pairs visually
inspected and look like genuine near-duplicates — threshold 5 has no
false-positive merges of different scenes on this dataset.

Still open: sync `data/merged` + `data/splits` + `outputs/dedup_review`
to Drive (Colab Cell 8); re-record the A5 baseline mAP for the 4-class
taxonomy (`bash scripts/run_baseline_eval.sh`).

The old CP1 numbers below (Kaggle-only, 2,009 raw / 2,218 annotations /
2-class) describe the **superseded single-source** milestone and are
kept only as a historical record.

---

## ⚠️ Update (2026-07-22): annotations_coco.json is bbox-only — masks come from labels/

Confirmed by inspecting a live annotation from the real dataset:
`{'id': 1, 'image_id': 1, 'category_id': 2, 'bbox': [...], 'area': ...,
'iscrowd': 0}` — no `segmentation` key at all, despite the dataset's own
README calling it "optional." Since this project needs **instance
segmentation** (Mask R-CNN in Track C, YOLO-seg in Track B), `bbox`
alone is not enough. `src/data/kaggle_prepare.py` now also reads
`labels/{image_stem}.txt` (4-point normalized quadrilaterals, one file
per image) and attaches each object's polygon as its COCO
`segmentation`, matched to the corresponding COCO annotation by
(image, category_id) in file order — before Crack-removal and
remapping. This means **`labels/` must be uploaded to Google Drive
alongside `images/` and `annotations_coco.json`** (the original
`COLAB_SETUP_GUIDE.md` said you didn't need it; that's now corrected).
`scripts/check_dataset_status.py` flags a missing/empty `labels/` at
Stage 1 so this can't silently produce mask-less training data.

## ⚠️ Pivot (2026-07-22): single Kaggle dataset, replaces the 3 Roboflow sources

Track A originally merged three separate Roboflow projects (UAG, Mithun,
Finder) into a unified 10-class D-code taxonomy, and that pipeline **did**
reach CP1 on the HPC (see git history up to commit `925edaa`). That
approach has since been **abandoned** in favour of a single Kaggle
dataset — Rome + Sacrofano road damage, 2,009 images, 3 classes
(Pothole / Crack / Manhole) — because it's a cleaner, pre-curated source
that doesn't need cross-taxonomy alias mapping or dedup across sources.

What changed:

- `src/data/downloader.py` and `src/data/merger.py` are **removed**.
  Downloading is now manual (Kaggle -> your machine -> Google Drive);
  see `COLAB_SETUP_GUIDE.md`.
- `src/data/kaggle_prepare.py` is **new** — it drops the Crack class
  entirely (out of scope for this project) and remaps the two remaining
  classes onto consecutive ids: `0: Pothole`, `1: Manhole`.
- `config.yaml` -> `classes` is now `{0: Pothole, 1: Manhole}` (was the
  10-class D-code map). `paths.data_merged` was renamed
  `paths.data_filtered` to match what that stage actually does now.
- The processing environment moved from the Sunway HPC to **Google
  Colab**, with the raw dataset stored on **Google Drive** (persistent)
  and everything else regenerated per-session (ephemeral, but
  deterministic — seed 42).
- `src/data/splitter.py`, `src/data/preprocessor.py`,
  `src/data/augmentor.py`, and the traditional-CV baseline
  (`src/models/baseline/traditional_cv.py`) are **unchanged in logic** —
  they were already generic over the class taxonomy. Only
  `src/evaluation/metrics.py::evaluate_baseline()` needed a small fix:
  it now scores only `"pothole"` detections against ground truth (there's
  no ground-truth Crack class left for `"crack"` detections to match).

## ✅ CP1 reached on the Kaggle dataset (2026-07-22, run in Google Colab)

`bash scripts/prepare_dataset.sh --full` completed cleanly against the
real Kaggle dataset on Google Drive:

- **Raw**: 2,009 images, 4,737 annotations (pothole 1,261 · crack 2,519 ·
  manhole 957), all with segmentation polygons attached from `labels/`.
- **Crack-removed**: 2,009 images kept (none deleted — 691 that were
  Crack-only became zero-annotation background images), 2,218
  annotations across `{pothole, manhole}` (1,261 + 957 = 2,218 exactly).
- **Splits**: train 1,406 / val 301 / test 302 — **exact** 70.0% / 15.0%
  / 15.0%, no leakage, no disk/JSON mismatches.
  - Pothole: 878 train / 190 val / 193 test
  - Manhole: 670 train / 151 val / 136 test
- **CP1 trigger**: `config.yaml -> paths.data_splits` = `data/splits`
  (already correct); `classes` = `{0: Pothole, 1: Manhole}`. Tracks B
  and C can point at `data/splits/` (or a teammate's local copy synced
  down from `RoadDamageCV/data/{filtered,splits}` on Drive — see
  `COLAB_SETUP_GUIDE.md` section 3).

- **A5 baseline recorded**: traditional CV mAP@0.5 = 0.000, mAP@[0.5:0.95]
  = 0.000 on the real test split (`outputs/reports/baseline_metrics.json`)
  — every AP/AR breakdown is exactly 0, consistent with this project's
  prior finding on the old dataset too. Confirms the report's problem
  statement that classical CV (Otsu/Canny) can't localize damage well
  enough to clear IoU thresholds, motivating the deep models in Tracks B/C.
- **Synced to Drive**: `data/filtered` + `data/splits` pushed to
  `RoadDamageCV/data/` (Colab Cell 7) — canonical layout confirmed
  (`filtered/`, `raw/`, `splits/{train,val,test}`) after an initial Drive
  UI refresh lag. Teammates can now mount this Drive folder, copy
  `filtered`+`splits` to local disk, and train — no reprocessing needed.

**Kaggle dataset is now fully settled end-to-end (2026-07-22).**

The old 3-Roboflow-dataset numbers below (20,859 raw images, D-code
classes, etc.) describe the **abandoned** dataset and are kept only as
a historical record of what that pipeline once produced.

---

## ✅ Implementation status — OLD dataset, historical record only (2026-07-16)

All Track A code was implemented, unit-tested (67/67 project tests green at
the time), and the pipeline was **run to completion on the HPC** against the
three Roboflow sources. Final dataset (now superseded):

- **Raw**: 20,859 images (uag v2 non-augmented 3,321 · mithun 7,655 · finder 9,883)
- **Merged**: 13,353 unique images, 16,095 annotations (7,506 near-duplicates removed
  at phash Hamming ≤ 5)
- **Splits**: train 9,347 / val 2,003 / test 2,003 (exactly 70/15/15, no leakage)
- **A5 baseline recorded**: traditional CV mAP@0.5 ≈ 0.00 on the real test split —
  confirmed the report's problem statement that classical CV fails on this task.

---

## A1/A2 — Get the dataset, remove the Crack class

**Files**: manual download (see `COLAB_SETUP_GUIDE.md`) + `src/data/kaggle_prepare.py`

```python
"""Prepare the Kaggle Rome/Sacrofano road damage dataset.

annotations_coco.json ships bbox only (no "segmentation") — confirmed
by inspecting a live annotation. Attaches each object's 4-point polygon
from labels/{image_stem}.txt as its COCO segmentation, drops the Crack
class entirely, and remaps the remaining two classes (Pothole, Manhole)
onto consecutive ids.
"""
import json
import shutil
from pathlib import Path

DROP_CATEGORY_NAMES = {"crack"}

def _load_polygon_labels(labels_path, width, height) -> dict[int, list[list[float]]]:
    """Parse one labels/*.txt file into {class_id: [pixel_poly, ...]},
    preserving line order per class."""
    ...  # see src/data/kaggle_prepare.py for the full implementation

def _attach_segmentation_polygons(coco, raw_labels_dir) -> int:
    """Match each annotation to a labels/*.txt line by (image, category_id),
    in file order, and set ann["segmentation"] = [pixel_poly]. Returns the
    count of annotations left with no polygon (missing/short labels file)."""
    ...  # see src/data/kaggle_prepare.py for the full implementation

def remove_crack_class(raw_coco_path, raw_images_dir, output_dir, raw_labels_dir=None) -> dict:
    with open(raw_coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    if raw_labels_dir is not None:
        _attach_segmentation_polygons(coco, Path(raw_labels_dir))

    kept_categories = [
        c for c in coco["categories"] if c["name"].strip().lower() not in DROP_CATEGORY_NAMES
    ]
    old_to_new_cat_id = {c["id"]: new_id for new_id, c in enumerate(kept_categories)}
    new_categories = [
        {"id": new_id, "name": c["name"], "supercategory": c.get("supercategory", "damage")}
        for new_id, c in enumerate(kept_categories)
    ]

    filtered_annotations = []
    for ann in coco["annotations"]:
        if ann["category_id"] not in old_to_new_cat_id:
            continue  # Crack annotation — dropped
        new_ann = dict(ann)  # carries the attached "segmentation" through
        new_ann["category_id"] = old_to_new_cat_id[ann["category_id"]]
        filtered_annotations.append(new_ann)

    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "annotations").mkdir(parents=True, exist_ok=True)
    for img in coco["images"]:
        src = Path(raw_images_dir) / img["file_name"]
        if src.exists():
            shutil.copy(src, output_dir / "images" / img["file_name"])

    filtered = {
        "info": coco.get("info", {}),
        "categories": new_categories,
        "images": coco["images"],  # every image kept, even if now zero-annotation
        "annotations": filtered_annotations,
    }
    with (output_dir / "annotations" / "instances.json").open("w", encoding="utf-8") as f:
        json.dump(filtered, f)
    return filtered
```

**Design notes:**
- Images that only had Crack annotations are **kept, not deleted** — they
  become valid zero-annotation background images (useful negative
  samples for training), just logged as a count.
- Category matching is by lowercased **name**, not the dataset's own id
  numbering (`0 Pothole, 1 Crack, 2 Manhole`), so a re-export that
  reorders categories still works.
- Polygon-to-annotation matching is by **(image, category_id), in file
  order** — the two formats derive from the same source polygons but
  don't share an explicit object id, so position within an
  (image, class) group is the only reliable link.
- These are coarse **4-point quadrilateral masks**, not freeform
  pixel-accurate polygons — a reasonable fit for the roughly-convex
  Pothole/Manhole classes kept here.

**Exit check:** `tests/test_kaggle_prepare.py` — Crack annotations are
dropped, `Pothole`/`Manhole` remap to `0`/`1`, all images (including
now-empty ones) are copied across, segmentation polygons are correctly
denormalized and attached when `labels/` is supplied, and the function
degrades gracefully if no category is literally named "Crack" or a
labels file is missing.

---

## A3 — Stratified Train/Val/Test Split

**File**: `src/data/splitter.py` — unchanged in logic from the original
implementation (it was already generic over class count/taxonomy). Only
the `__main__` block's config key changed: reads
`cfg["paths"]["data_filtered"]` instead of the old `data_merged`.

```python
"""
Stratified 70/15/15 split by each image's dominant class (most-annotated
class in that image), seed=42. Pools/folds ultra-rare dominant-class
strata (< 7 images) so StratifiedShuffleSplit cannot crash on tiny classes
across the two chained splits.
"""
import json
import shutil
from pathlib import Path
from collections import Counter
from sklearn.model_selection import StratifiedShuffleSplit

MIN_STRATUM_SIZE = 7

def get_dominant_class(annotations_for_image):
    counts = Counter(a["category_id"] for a in annotations_for_image)
    return counts.most_common(1)[0][0] if counts else -1

def split_dataset(merged_coco_path, images_dir, output_dir,
                   train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    with open(merged_coco_path) as f:
        coco = json.load(f)

    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    image_ids = [img["id"] for img in coco["images"]]
    dominant_classes = [get_dominant_class(anns_by_image.get(iid, [])) for iid in image_ids]

    stratum_counts = Counter(dominant_classes)
    strata = [c if stratum_counts[c] >= MIN_STRATUM_SIZE else -999 for c in dominant_classes]
    pooled_counts = Counter(strata)
    if 0 < pooled_counts.get(-999, 0) < MIN_STRATUM_SIZE:
        largest = max((s for s in pooled_counts if s != -999), key=pooled_counts.get)
        strata = [largest if s == -999 else s for s in strata]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
    train_idx, rest_idx = next(sss1.split(image_ids, strata))

    rest_ids = [image_ids[i] for i in rest_idx]
    rest_strata = [strata[i] for i in rest_idx]

    relative_test_size = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_size, random_state=seed)
    val_idx, test_idx = next(sss2.split(rest_ids, rest_strata))

    splits = {
        "train": [image_ids[i] for i in train_idx],
        "val":   [rest_ids[i] for i in val_idx],
        "test":  [rest_ids[i] for i in test_idx],
    }
    # ... writes {output_dir}/{split}/images/ + annotations.json, clears
    # stale split dirs first, asserts no image_id leaks across splits.
    return splits
```

**Exit check:** `tests/test_splitter.py` — no image_id in more than one
split; class distribution within ±5% across splits; regression test for
the singleton-dominant-class edge case.

---

## A4 — Preprocessing & Augmentation

Unchanged — `src/data/preprocessor.py` (`is_blurry`, `letterbox_resize`,
`normalise`) and `src/data/augmentor.py` (`get_train_transform`, with an
albumentations 1.x/2.x compatibility shim for `RandomResizedCrop`) are
generic over the dataset and needed no changes for the pivot.

**Exit check:** `tests/test_preprocessor.py`.

---

## A5 — Traditional CV Baseline

Unchanged detection logic (`src/models/baseline/traditional_cv.py`,
Otsu/Canny/morphology/connected-components). The **evaluation wrapper**
(`src/evaluation/metrics.py::evaluate_baseline()`) was updated for the
2-class taxonomy:

```python
def evaluate_baseline(test_split_dir, gt_json, config) -> dict:
    ...
    for det in detect(frame, config):
        if det.class_name != "pothole":
            continue  # no ground-truth Crack class left to match against
        coco_dt_list.append({
            "image_id": img_info["id"],
            "category_id": 0,  # Pothole
            "bbox": list(det.bbox),
            "score": 1.0,
        })
    ...
```

**Exit check:** `tests/test_traditional_cv.py`. Expect a low mAP once run
on real data — that's the intended result, motivating the learned models
in Tracks B/C.

---

## Track A summary checklist (post-pivot)

- [x] Code implemented and tested (72/72 project tests green)
- [x] Kaggle dataset identified, Crack-removal + remap + segmentation-attach logic written and tested
- [x] Colab/Drive workflow documented (`COLAB_SETUP_GUIDE.md`, `dataset_preparation.md`)
- [x] Ran `bash scripts/prepare_dataset.sh --full` against the real Kaggle
      data in Colab — 2,009 raw -> 2,218 annotations (Pothole/Manhole) ->
      1,406/301/302 exact 70/15/15 split, no leakage, no mismatches
- [x] A5 baseline recorded: mAP@0.5 = 0.000, mAP@[0.5:0.95] = 0.000
      (`outputs/reports/baseline_metrics.json`) — expected result
- [x] Synced `data/filtered` + `data/splits` to `RoadDamageCV/data/` on
      Drive (Cell 7) — teammates can pull the processed dataset without
      re-running the pipeline
- [x] **CP1 reached (single Kaggle source)**: `config.yaml ->
      paths.data_splits` = `data/splits` — since superseded by the
      merge below, taxonomy is no longer `{0: Pothole, 1: Manhole}`
- [x] `src/data/merge_sources.py` written and tested — merges Kaggle +
      RDD Dataset 11 onto the fixed 4-class taxonomy
      (`Pothole, Manhole, Alligator Crack, Patch`), Pothole unified by
      name across sources, cross-source dedup with audit log
- [x] Ran `bash scripts/prepare_dataset.sh --full` against both real
      sources (Kaggle + RDD Dataset 11 v2) in Colab — 2,503 merged
      images / 4,519 annotations across 4 classes -> 1,752/375/376
      exact 70/15/15 split, no leakage, no mismatches
- [x] `src/data/coco_to_yolo.py::prepare_yolo_real_dataset()` written
      and tested — closes a real gap where the stub dataset had a
      COCO->YOLO-seg (polygon) conversion but the real split didn't;
      wired into `prepare_dataset.sh` as step A3b. Also fixed
      out-of-bounds polygon points (export rounding noise, e.g.
      x=642.0 on a 640-wide image) to clamp instead of crash.
- [x] **CP1 reached (merged 4-class dataset)**: `config.yaml ->
      paths.data_splits` = `data/splits`, `classes` = the 4-class
      taxonomy — Tracks B and C's `num_classes` follows automatically
- [x] Eyeballed `outputs/dedup_review/` (24 sample pairs) — all look
      like genuine near-duplicates, no false-positive merges
- [ ] **Not yet done**: sync `data/merged` + `data/splits` +
      `outputs/dedup_review` to Drive (Cell 8) — not yet confirmed done
      for this merged run
- [ ] **Not yet done**: re-record the A5 baseline mAP for the 4-class
      taxonomy (`bash scripts/run_baseline_eval.sh`) — the recorded
      0.000/0.000 above is from the old 2-class run
- [ ] **CP1 re-notify pending**: once the above are done, notify Lui
      (Track B) and Irene (Track C) that `data/splits/` now reflects
      the merged 4-class dataset
- [x] `scripts/hpc_fetch_dataset.sh` added — for teammates training on
      the HPC instead of Colab, who have no browser for an interactive
      Google sign-in. Downloads `data/splits/` from a link-shared Drive
      folder via `gdown` (no OAuth needed), replacing it wholesale each
      run. Documented in `dataset_preparation.md` section 6. Note:
      `drive.mount()`-style live mounting is Colab-only and cannot be
      done on a teammate's behalf by anyone else (including an AI
      assistant) — it requires their own interactive Google consent.
