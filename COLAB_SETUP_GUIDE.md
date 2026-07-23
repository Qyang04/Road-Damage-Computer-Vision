# Track A on Google Colab — setup guide

This replaces the old HPC/Roboflow workflow. Track A now merges **three**
sources into one dataset:

- **Kaggle** "Road Damage" (Rome + Sacrofano), 2,009 images — classes
  Pothole / Crack / Manhole. Crack is dropped (out of scope); Pothole
  and Manhole survive.
- **RDD Dataset 11** (Roboflow, workspace "YOLO"), 616 images — classes
  Pothole / Alligator Crack / Patch. All three classes are kept.
- **Pothole-Mix** (CNR, 6 sub-datasets combined) — ships pixel-level
  semantic masks, not COCO, and its images originally sit in one flat
  pool with no class label at all. Each image is manually sorted by
  hand into one of four class folders on Drive first (section 1c),
  then `src/data/pothole_mix_prepare.py` converts each folder's masks
  into COCO polygons. Adds two new classes — Longitudinal Crack and
  Transverse Crack — that neither Kaggle nor RDD have.

All three are merged onto one fixed **6-class taxonomy** —
`Pothole, Manhole, Alligator Crack, Patch, Longitudinal Crack,
Transverse Crack` — with `Pothole` and `Alligator Crack` collapsed
across whichever sources contribute them, not counted twice. Colab does
all the processing against Google Drive, where all three raw datasets
live. Pothole-Mix is optional — if you skip section 1c, everything else
in this guide still works with just Kaggle + RDD, minus the two crack
subtypes.

## 0. One-time Drive cleanup (do this first if you've run this before)

If you set up Drive before this canonical layout was settled, you may
have leftover folders from earlier, abandoned attempts:

- `RoadDamageCV/data_processed/` — an old backup destination name,
  possibly containing pre-pivot debris (`mithun_road_damage`,
  `road_damage_finder`, `merged/`) mixed in with newer output.
- `RoadDamageCV/merged/`, `RoadDamageCV/raw/`, `RoadDamageCV/stub/`
  sitting directly under `RoadDamageCV/` (no `data/` wrapper) — an even
  older leftover, likely from before this Colab workflow existed.

None of these are read by anything. Open each one in the Drive UI,
confirm it's not `RoadDamageCV/data/` (the one canonical folder this
guide uses), and delete it. If you already completed the single-source
Kaggle-only setup from before, `RoadDamageCV/data/filtered/` from that
earlier layout is also now obsolete (renamed/restructured below) — safe
to delete once the new pipeline runs successfully.

## 1. Why Drive, and what goes where

Colab's local disk (`/content/...` outside `/content/drive/`) is wiped
every time the runtime recycles. Drive is the only thing that persists
across sessions, so:

- **All three raw datasets** (the things you can't regenerate) live on
  Drive.
- **The git repo / code** is cloned fresh into `/content/` each session
  — it's cheap to re-clone, no need to keep it on Drive.
- **Derived data** (merged COCO, splits, dedup review images) is *also*
  persisted to Drive, at the same canonical location — because your
  teammates need to just mount your Drive and train, not re-run the
  whole pipeline themselves. Cell 8 writes it there; section 3 shows how
  a teammate pulls it back down.

Drive mirrors the repo's own `data/`/`outputs/` folders exactly, one
canonical tree, no separate `data_processed` name to keep track of:

```
RoadDamageCV/
├── data/
│   ├── raw/
│   │   ├── kaggle_road_damage/   <- Kaggle source (you upload this once)
│   │   ├── rdd_road_damage/      <- RDD Dataset 11 source (you upload this once)
│   │   └── pothole_mix/          <- Pothole-Mix source, manually sorted (section 1c)
│   ├── merged/                   <- output of merge_sources.py (Cell 8 pushes this)
│   └── splits/                   <- output of splitter.py, ready to train against (Cell 8 pushes this)
└── dedup_review/                 <- side-by-side duplicate-check images, for you to eyeball (Cell 8 pushes this)
```

(`data/prepared/kaggle/` and `data/prepared/pothole_mix/` — the
intermediate per-source outputs, already-Crack-removed or
already-mask-converted but not yet merged — are deliberately *not*
pushed to Drive; they're throwaway intermediate steps, regenerated
locally each session in a couple of seconds/minutes.)

### Folder 1 to create in Google Drive: Kaggle

```
RoadDamageCV/data/raw/kaggle_road_damage/
├── images/                  <- all 2,009 .jpg files, flat
├── labels/                  <- one .txt quad-polygon file per image
└── annotations_coco.json    <- COCO bbox annotations from Kaggle
```

Download the dataset from Kaggle to your laptop, unzip it, and upload
`images/`, `labels/`, and `annotations_coco.json` there.

**`labels/` is required, not optional**, despite the dataset's own README
listing it under "advanced usage": `annotations_coco.json` ships **bbox
only** — verified by inspecting a live annotation
(`{'id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd'}`, no
`segmentation` key at all). `src/data/kaggle_prepare.py` pulls the
4-point quadrilateral polygon for each object from
`labels/{image_stem}.txt` and attaches it as that annotation's COCO
`segmentation` field before Crack-removal. Skip uploading `labels-YOLO/`
and the dataset's own conversion scripts — not needed.

### Folder 2 to create in Google Drive: RDD Dataset 11

```
RoadDamageCV/data/raw/rdd_road_damage/
├── train/
│   ├── _annotations.coco.json
│   └── (images...)
├── valid/
│   ├── _annotations.coco.json
│   └── (images...)
└── test/
    ├── _annotations.coco.json
    └── (images...)
```

On Roboflow, open **RDD Dataset 11** → Dataset tab → pick **version v2
("Trainvaltest", 616 images)**, not v3/v4 — those have baked-in
augmentation (rotation ±15°, 2-3x outputs per image), which would
duplicate-count real images as if they were more data. From the format
dropdown, pick **COCO Segmentation** (this dataset ships real polygon
masks natively — no bbox-workaround needed, unlike Kaggle). Download,
unzip, and upload the whole export — it comes pre-split into
`train/valid/test` subfolders, each with its own `_annotations.coco.json`;
upload that structure as-is. `src/data/merge_sources.py` finds every
`_annotations.coco.json` recursively, so Roboflow's own split doesn't
need to be undone manually — it's just re-merged and re-split by this
project's own stratified 70/15/15 splitter afterward.

If Drive's web upload is slow for many small files, zip each source
before uploading and unzip it in Colab instead (Cell 3 shows both paths
for Kaggle; the same pattern applies to RDD).

### Folder 3 to create in Google Drive: Pothole-Mix (optional, manual)

Pothole-Mix is a different shape of problem than the other two sources:
it ships pixel-level **semantic masks** (one raster mask per image, no
polygon/JSON annotation anywhere), and its images all sit in one flat
pool across 6 sub-datasets with no per-class label. There's no
automated way to know which image shows which damage class, so this
step is manual — you sort each image by eye into a class folder, once.

**Target layout** — the same shape `src/data/pothole_mix_prepare.py`
expects, and the shape `CLASS_FOLDER_MAP` in that file maps to the
taxonomy:

```
RoadDamageCV/data/raw/pothole_mix/
├── Aligator crack/
│   ├── Images/       <- one image per file
│   └── Masks/        <- same filename stem as its image (extension can differ)
├── Longitudinal crack/
│   ├── Images/
│   └── Masks/
├── Transverse crack/
│   ├── Images/
│   └── Masks/
└── Potholes/
    ├── Images/
    └── Masks/
```

Steps, done once in a Colab notebook against your Drive (not the repo —
this is raw-data organization, before anything is cloned or converted):

**3a. Sort images into class folders by hand.** Open the Pothole-Mix
download, look at each image, and move it into the matching
`<class>/Images/` folder above. This is the only step that can't be
scripted — it's the classification itself.

**3b. Match each class's images to their masks.** All of Pothole-Mix's
masks live in one central `masks/` folder, named to match their image
(e.g. `004.png` mask for `004.png` image). For each class folder, find
the matching mask and copy it into that class's `Masks/` subfolder:

```python
import shutil
from pathlib import Path

root = Path("/content/drive/MyDrive/Road Damage Detection")
central_masks_dir = root / "masks"
class_folders = ["Aligator crack", "Longitudinal crack", "Transverse crack", "Potholes"]

for class_name in class_folders:
    images_dir = root / class_name / "Images"
    masks_dir = root / class_name / "Masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    matched = 0
    unmatched = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue
        mask_candidates = list(central_masks_dir.glob(image_path.stem + ".*"))
        if not mask_candidates:
            unmatched.append(image_path.name)
            continue
        shutil.copy(mask_candidates[0], masks_dir / mask_candidates[0].name)
        matched += 1

    print(class_name + ": matched " + str(matched) + " mask(s)")
    if unmatched:
        print("    No mask found for " + str(len(unmatched)) + " image(s): " + str(unmatched[:10]))
```

**3c. Verify counts, then remove genuinely unmatched images.** Some
Pothole-Mix images (e.g. from the RGB-D video companion material) never
had a mask produced for them at all — that's expected, not a matching
bug. Count images vs. masks per class:

```python
for class_name in class_folders:
    n_images = sum(1 for p in (root / class_name / "Images").iterdir() if p.is_file())
    n_masks = sum(1 for p in (root / class_name / "Masks").iterdir() if p.is_file())
    status = "OK" if n_images == n_masks else "MISMATCH"
    print(class_name + ": Images=" + str(n_images) + " Masks=" + str(n_masks) + " (" + status + ")")
```

If a class shows a mismatch, move that class's images with no matching
mask out to a holding folder (e.g. `Pothole-Mix/` at the Drive root) so
they don't get picked up later:

```python
holding_dir = root / "Pothole-Mix"
holding_dir.mkdir(parents=True, exist_ok=True)

for class_name in class_folders:
    images_dir = root / class_name / "Images"
    masks_dir = root / class_name / "Masks"
    mask_stems = {p.stem for p in masks_dir.iterdir() if p.is_file()}

    moved = 0
    for image_path in sorted(images_dir.iterdir()):
        if image_path.is_file() and image_path.stem not in mask_stems:
            shutil.move(str(image_path), str(holding_dir / image_path.name))
            moved += 1
    if moved:
        print(class_name + ": moved " + str(moved) + " unmatched image(s) out")
```

**3d. Visually verify the mask actually segments the right region.**
Overlay each mask on its image and eyeball a handful per class — this
catches subtle mask/image misalignment before it reaches training.

```python
import cv2
import numpy as np
from pathlib import Path

overlay_color = (0, 0, 255)  # red, in OpenCV's BGR order
alpha = 0.5  # overlay transparency

for class_name in class_folders:
    images_dir = root / class_name / "Images"
    masks_dir = root / class_name / "Masks"
    overlay_dir = root / class_name / "Overlay"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue
        mask_candidates = list(masks_dir.glob(image_path.stem + ".*"))
        if not mask_candidates:
            skipped.append(image_path.name)
            continue

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_candidates[0]))
        if image is None or mask is None:
            skipped.append(image_path.name)
            continue
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        flat = mask.reshape(-1, mask.shape[-1])
        colours, counts = np.unique(flat, axis=0, return_counts=True)
        background_colour = colours[np.argmax(counts)]
        foreground = np.any(mask != background_colour, axis=-1)

        overlay = image.copy()
        overlay[foreground] = overlay_color
        blended = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        cv2.imwrite(str(overlay_dir / image_path.name), blended)
        written += 1

    print(class_name + ": wrote " + str(written) + " overlay image(s) to " + str(overlay_dir))
    if skipped:
        print("    Skipped " + str(len(skipped)) + " image(s): " + str(skipped[:10]))
```

```python
from IPython.display import Image, display

for class_name in class_folders:
    for path in sorted((root / class_name / "Overlay").glob("*"))[:2]:
        print(class_name, "-", path.name)
        display(Image(filename=str(path), width=400))
```

`Overlay/` is a QA-only folder — it's never read by
`pothole_mix_prepare.py` (section 2), so it's fine to leave it in place
or delete it once you're satisfied the masks line up.

If you ever re-sort or rename images after already generating `Overlay/`
(e.g. to fix filename collisions across classes), delete each class's
`Overlay/` folder before re-running 3d — otherwise stale overlays from
the old names/masks can sit alongside the new ones with no way to tell
which is current:

```python
import shutil

for class_name in class_folders:
    overlay_dir = root / class_name / "Overlay"
    if overlay_dir.exists():
        shutil.rmtree(overlay_dir)
        print("Cleared " + str(overlay_dir))
```

Once `Images/`/`Masks/` counts match and the overlays look right for
all four classes, upload/sync the whole `Aligator crack/`,
`Longitudinal crack/`, `Transverse crack/`, and `Potholes/` folders (just
their `Images/`/`Masks/` subfolders — not `Overlay/`) into
`RoadDamageCV/data/raw/pothole_mix/` in the layout shown above the
steps, ready for `src/data/pothole_mix_prepare.py` to read directly.

## 2. Colab notebook — cells in order

Create a new notebook (colab.research.google.com -> New notebook) and
set **Runtime -> Change runtime type -> GPU** if you'll also be
training, not just preparing data.

### Cell 1 — mount Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

You'll get a browser auth popup the first time; approve it.

### Cell 2 — clone the repo and install dependencies

Plain `git clone https://github.com/...` fails in Colab
(`fatal: could not read Username for 'https://github.com'`) because
GitHub dropped password auth over HTTPS and Colab has no browser
session to fall back on — so you need a **Personal Access Token (PAT)**.

**One-time, on github.com:** Settings -> Developer settings -> Personal
access tokens -> Fine-grained tokens -> generate one scoped to just
`Qyang04/Road-Damage-Computer-Vision` with **Contents: Read** (add
**Read and write** if you'll also push from Colab). Copy the token —
GitHub only shows it once.

```python
import getpass
token = getpass.getpass("GitHub PAT: ")

%cd /content
!git clone https://{token}@github.com/Qyang04/Road-Damage-Computer-Vision.git
del token  # don't leave it sitting in a notebook variable

%cd /content/Road-Damage-Computer-Vision
!git checkout Track-A
!pip install -q -r requirements-track-a.txt
```

Or store the token once under Colab's **Secrets** panel (key icon in
the left sidebar) as e.g. `GITHUB_PAT`, and use
`token = userdata.get("GITHUB_PAT")` (`from google.colab import userdata`)
instead of the `getpass` prompt on every future run.

Either way, the token only ever lives in Colab's runtime memory and the
git remote URL — never written to a file that gets committed. If a cell
prints it by mistake, revoke it on GitHub and generate a new one.

This installs `requirements-track-a.txt`, **not** `requirements-dev.txt`
— the full project's dependency file pulls in torch, torchvision,
ultralytics, and the mmdet/mmengine/openmim stack for Tracks B/C
(1.5+ GB, not needed just to prepare data, and it triggers a wall of
harmless `pip's dependency resolver...` conflict warnings against
unrelated Colab-preinstalled tools). Only install `requirements-dev.txt`
instead if you're also going to run the **full** `check_code.sh` suite
or work on Track B/C/D code in the same session.

### Cell 3 — get all raw datasets from Drive into the repo's working copy

```python
import shutil
from pathlib import Path

repo_raw = Path("/content/Road-Damage-Computer-Vision/data/raw")
drive_raw = Path("/content/drive/MyDrive/RoadDamageCV/data/raw")

for name in ("kaggle_road_damage", "rdd_road_damage", "pothole_mix"):
    src, dst = drive_raw / name, repo_raw / name
    if not src.exists():
        print("Skipping " + name + " (not found on Drive)")
        continue
    if dst.exists():
        shutil.rmtree(dst)
    # Copying (not symlinking) onto local disk makes the thousands of
    # small file reads during dedup/hash/copy steps fast — Drive-backed
    # I/O for many small files is slow over FUSE.
    shutil.copytree(src, dst)
    n = sum(1 for _ in dst.rglob("*") if _.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Copied {name}: {n} images")
```

`pothole_mix` is optional — if you didn't do section 1c, it just prints
"Skipping" and the pipeline runs on Kaggle + RDD only.

If you uploaded a zip instead of a folder for any source, unzip it into
the matching `repo_raw / name` path instead of the copytree call for
that one, e.g.:

```python
!cp /content/drive/MyDrive/RoadDamageCV/data/raw/rdd_road_damage.zip /content/
!unzip -q /content/rdd_road_damage.zip -d /content/Road-Damage-Computer-Vision/data/raw/rdd_road_damage
```

### Cell 4 — run the pipeline

```python
!bash scripts/prepare_dataset.sh --full
```

Runs, in order: `kaggle_prepare` (Crack removed, segmentation attached),
`pothole_mix_prepare` (if `data/raw/pothole_mix/` exists — converts each
class folder's masks into COCO polygons via contour-finding), then
`merge_sources` (all present sources combined onto the 6-class
taxonomy, cross-source dedup at Hamming distance ≤5), a dedup
review-image dump, `splitter` (stratified 70/15/15), then `coco_to_yolo`
— this last step writes a `labels/` folder of real **polygon** (not
bbox) YOLO-seg labels next to each split's existing `images/`, plus
`data/splits/dataset.yaml`, so Track B's YOLOv11-seg has a ready-to-train
real-data conversion instead of only the stub-data one. Expect a status
report at each stage, ending with per-class counts for `Pothole,
Manhole, Alligator Crack, Patch, Longitudinal Crack, Transverse Crack`
in the 70/15/15 split.

### Cell 5 — sanity-check the code (optional but recommended once)

```python
!bash scripts/check_code.sh --track-a
```

Use `--track-a`, not the full suite — the full suite also collects
Track B/C/D tests that need torch/fastapi, not installed here.

### Cell 6 — eyeball the dedup decisions (recommended)

```python
from IPython.display import Image, display
from pathlib import Path

for p in sorted(Path("outputs/dedup_review").glob("*.jpg")):
    print(p.name)
    display(Image(filename=str(p)))
```

Each image is a dropped-vs-kept pair (red divider between them). The
filename encodes the Hamming distance (`pair_00_dist03.jpg`, etc.) —
high-distance pairs are the ones to scrutinise: if a high-distance pair
shows two genuinely **different** scenes, re-run Cell 4 with a stricter
threshold: `!bash scripts/prepare_dataset.sh --full 3`.

### Cell 7 — traditional-CV baseline (optional, Track A5)

```python
!bash scripts/run_baseline_eval.sh
```

Writes `outputs/reports/baseline_metrics.json`. Expect a very low mAP —
that's the intended result, demonstrating that classical CV (Otsu/Canny)
is inadequate for this task and motivating the learned models in
Tracks B/C.

### Cell 8 — persist everything back to Drive (you run this)

This is the step that lets teammates skip the whole pipeline, and lets
you review the dedup decisions outside Colab:

```python
import shutil
from pathlib import Path

drive_root = Path("/content/drive/MyDrive/RoadDamageCV")
local_root = Path("/content/Road-Damage-Computer-Vision")

# Wipe each destination first — copytree(dirs_exist_ok=True) only
# overwrites files with a matching path, it never deletes anything
# already there. Without this, an old run's leftovers accumulate
# forever alongside new output instead of being replaced by it.
for rel_src, rel_dst in [
    ("data/merged", "data/merged"),
    ("data/splits", "data/splits"),
    ("outputs/dedup_review", "dedup_review"),
]:
    dest = drive_root / rel_dst
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(local_root / rel_src, dest)
print("Synced data/merged, data/splits, and dedup_review to Drive.")

# Also zip data/splits into one file — HPC teammates download this
# zip (see section 3's "Teammates on HPC" below), not the raw folder.
# gdown's --folder mode throttles/fails partway through on folders with
# many small files (Google Drive's per-file download quota applies
# across the whole folder-download session); a single zip has none of
# that problem. Zip the *contents* of data/splits (not the folder
# itself), so unzipping on the other end drops train/val/test straight
# into data/splits/ with no extra nesting.
zip_path = drive_root / "data" / "splits.zip"
zip_path.unlink(missing_ok=True)
shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=local_root / "data" / "splits")
print(f"Zipped data/splits -> {zip_path}")
```

Only `merged/`, `splits/`, `splits.zip`, and `dedup_review/` are pushed
— `raw/{kaggle_road_damage,rdd_road_damage,pothole_mix}/` already live
on Drive (you uploaded/organized them once in section 1) and don't
change, so there's no need to re-upload those images every time.
`dedup_review/` lands at `RoadDamageCV/dedup_review/` (not nested under
`data/`, since it's a QA artifact, not training data) so you can open it
directly in the Drive web UI to verify the duplicate-removal decisions
without needing Colab at all.

After this cell, right-click `RoadDamageCV/data/splits.zip` in the
Drive UI -> Share -> "Anyone with the link" -> Viewer, once. HPC
teammates use that same link every time you re-sync (section 3).

## 3. Teammates: mount your Drive, copy the processed data, train

This is the actual handoff — a teammate never needs to touch Kaggle,
Roboflow, or the Pothole-Mix sorting, or run
`kaggle_prepare`/`pothole_mix_prepare`/`merge_sources`/`splitter` at
all. They need read access to your Drive folder (share `RoadDamageCV/`
with them, or have them copy it into their own Drive), then in their own
Colab notebook:

```python
from google.colab import drive
drive.mount("/content/drive")

import getpass
token = getpass.getpass("GitHub PAT: ")
!git clone https://{token}@github.com/Qyang04/Road-Damage-Computer-Vision.git
del token
%cd /content/Road-Damage-Computer-Vision
!git checkout Track-A
!pip install -q -r requirements-dev.txt   # full deps — they're training, not just prepping data

import shutil
from pathlib import Path

drive_data = Path("/content/drive/MyDrive/RoadDamageCV/data")  # your Drive path, or theirs if you shared/copied it
local_data = Path("/content/Road-Damage-Computer-Vision/data")

for stage in ("merged", "splits"):
    dest = local_data / stage
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(drive_data / stage, dest)
print("Copied merged/splits from Drive -> local disk. Ready to train.")
```

That copy-to-local step matters: training reads the dataset once per
image per epoch, and Drive's mount is a network filesystem (FUSE) —
reading thousands of small files from it repeatedly for many epochs is
much slower than reading local disk. Copying once at the start of the
session (a few seconds for this dataset's size) avoids that entirely.

After that, `config.yaml -> paths.data_splits` (`data/splits`, relative
to the repo root) already points at the right place, and `classes` is
already the 6-class taxonomy — whatever training script they run
(Track B's YOLOv11, Track C's Mask R-CNN) just works, with no dataset
setup of their own.

Because the pipeline is deterministic (seed 42), if a teammate ever
*does* want to regenerate it themselves instead of copying your
processed copy, they'd get byte-identical `merged`/`splits` from the
same raw inputs (including a byte-identical Pothole-Mix conversion, as
long as they copy your already-sorted `data/raw/pothole_mix/` rather
than re-sorting images themselves) — but that's a fallback, not the
intended workflow.

### Teammates on HPC instead of Colab

Some teammates train on the university HPC, not Colab, and can't mount
Google Drive interactively (`drive.mount()` needs a live browser OAuth
popup, which a headless HPC job can't provide). For them, share the
**public Drive link to `RoadDamageCV/data/splits.zip`** (the zip Cell 8
produces — Drive UI: right-click `splits.zip` -> Share -> "Anyone with
the link"), not a raw folder link, then on the HPC:

```bash
bash scripts/hpc_fetch_dataset.sh "<your Drive splits.zip share link>"
```

This downloads `splits.zip` as one file via `gdown` and unzips it into
`data/splits/` (no OAuth needed for a public link) — see
`scripts/hpc_fetch_dataset.sh` for details. It always wholesale-replaces
the local `data/splits/`, so there's nothing to merge or reconcile
manually.

**Why a zip, not a folder link:** `gdown --folder` downloads a folder's
files one at a time, and Google Drive applies its per-file download
quota across that whole session — with `data/splits/` containing
thousands of small image files, teammates were hitting throttling
partway through, leaving an incomplete download with no clear signal
of what was missing. A single zip is one file, one download, no
per-file quota to trip.

## 4. What changed from the two-source (Kaggle + RDD) workflow

- `src/data/pothole_mix_prepare.py` is new — converts each manually
  sorted Pothole-Mix class folder's `Images/`+`Masks/` pair into COCO
  polygon annotations (one polygon per disconnected foreground blob in
  the mask, via `cv2.findContours`) under that folder's class name.
  Skipped entirely by `scripts/prepare_dataset.sh` if
  `data/raw/pothole_mix/` doesn't exist, so it's an optional third
  source, not a hard requirement.
- `src/data/merge_sources.py`'s taxonomy grew from 4 to 6 classes —
  `Longitudinal Crack` and `Transverse Crack` are new, contributed only
  by Pothole-Mix. Category-name matching (`normalise_category_name`)
  works the same way as before, just against a longer canonical list.
- `config.yaml`: `classes` is now the 6-class taxonomy (was
  `{0: Pothole, 1: Manhole, 2: Alligator Crack, 3: Patch}`). New
  `paths.data_pothole_mix_prepared` (`data/prepared/pothole_mix`) is
  `pothole_mix_prepare.py`'s intermediate output, mirroring
  `paths.data_kaggle_prepared`.
- `scripts/prepare_dataset.sh` now runs `kaggle_prepare` ->
  (`pothole_mix_prepare` if present) -> `merge_sources` -> dedup review
  -> `splitter` -> `coco_to_yolo`.
- Section 1c above (manual class-sorting + mask-matching + overlay
  verification, all done in ad-hoc Drive/Colab cells before anything
  touches the repo) is new — Pothole-Mix has no per-image class label
  to begin with, unlike Kaggle/RDD which are pre-labeled.
