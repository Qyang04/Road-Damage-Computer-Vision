# Track A on Google Colab — setup guide

This replaces the old HPC/Roboflow workflow. Track A now merges **two**
manually-downloaded sources into one dataset:

- **Kaggle** "Road Damage" (Rome + Sacrofano), 2,009 images — classes
  Pothole / Crack / Manhole. Crack is dropped (out of scope); Pothole
  and Manhole survive.
- **RDD Dataset 11** (Roboflow, workspace "YOLO"), 616 images — classes
  Pothole / Alligator Crack / Patch. All three classes are kept.

The two are merged onto one fixed 4-class taxonomy —
`Pothole, Manhole, Alligator Crack, Patch` — with `Pothole` from both
sources collapsed into a single class, not counted twice. Colab does
all the processing against Google Drive, where both raw datasets live.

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

- **Both raw datasets** (the things you can't regenerate) live on Drive.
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
│   │   └── rdd_road_damage/      <- RDD Dataset 11 source (you upload this once)
│   ├── merged/                   <- output of merge_sources.py (Cell 8 pushes this)
│   └── splits/                   <- output of splitter.py, ready to train against (Cell 8 pushes this)
└── dedup_review/                 <- side-by-side duplicate-check images, for you to eyeball (Cell 8 pushes this)
```

(`data/prepared/kaggle/` — the intermediate Crack-removed-but-not-yet-
merged Kaggle output — is deliberately *not* pushed to Drive; it's a
throwaway intermediate step, regenerated locally each session in a
couple of seconds.)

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

### Cell 3 — get both raw datasets from Drive into the repo's working copy

```python
import shutil
from pathlib import Path

repo_raw = Path("/content/Road-Damage-Computer-Vision/data/raw")
drive_raw = Path("/content/drive/MyDrive/RoadDamageCV/data/raw")

for name in ("kaggle_road_damage", "rdd_road_damage"):
    src, dst = drive_raw / name, repo_raw / name
    if dst.exists():
        shutil.rmtree(dst)
    # Copying (not symlinking) onto local disk makes the thousands of
    # small file reads during dedup/hash/copy steps fast — Drive-backed
    # I/O for many small files is slow over FUSE.
    shutil.copytree(src, dst)
    n = sum(1 for _ in dst.rglob("*") if _.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Copied {name}: {n} images")
```

If you uploaded a zip instead of a folder for either source, unzip it
into the matching `repo_raw / name` path instead of the copytree call
for that one, e.g.:

```python
!cp /content/drive/MyDrive/RoadDamageCV/data/raw/rdd_road_damage.zip /content/
!unzip -q /content/rdd_road_damage.zip -d /content/Road-Damage-Computer-Vision/data/raw/rdd_road_damage
```

### Cell 4 — run the pipeline

```python
!bash scripts/prepare_dataset.sh --full
```

Runs, in order: `kaggle_prepare` (Crack removed, segmentation attached),
`merge_sources` (Kaggle + RDD combined onto the 4-class taxonomy,
cross-source dedup at Hamming distance ≤5), a dedup review-image dump,
`splitter` (stratified 70/15/15), then `coco_to_yolo` — this last step
writes a `labels/` folder of real **polygon** (not bbox) YOLO-seg labels
next to each split's existing `images/`, plus `data/splits/dataset.yaml`,
so Track B's YOLOv11-seg has a ready-to-train real-data conversion
instead of only the stub-data one. Expect a status report at each stage,
ending with per-class counts for `Pothole, Manhole, Alligator Crack,
Patch` in the 70/15/15 split.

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
```

Only `merged/`, `splits/`, and `dedup_review/` are pushed —
`raw/{kaggle_road_damage,rdd_road_damage}/` already live on Drive (you
uploaded them once in section 1) and don't change, so there's no need
to re-upload those images every time. `dedup_review/` lands at
`RoadDamageCV/dedup_review/` (not nested under `data/`, since it's a
QA artifact, not training data) so you can open it directly in the
Drive web UI to verify the duplicate-removal decisions without needing
Colab at all.

## 3. Teammates: mount your Drive, copy the processed data, train

This is the actual handoff — a teammate never needs to touch Kaggle or
Roboflow, or run `kaggle_prepare`/`merge_sources`/`splitter` at all.
They need read access to your Drive folder (share `RoadDamageCV/` with
them, or have them copy it into their own Drive), then in their own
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
already the 4-class taxonomy — whatever training script they run
(Track B's YOLOv11, Track C's Mask R-CNN) just works, with no dataset
setup of their own.

Because the pipeline is deterministic (seed 42), if a teammate ever
*does* want to regenerate it themselves instead of copying your
processed copy, they'd get byte-identical `merged`/`splits` from the
same raw inputs — but that's a fallback, not the intended workflow.

## 4. What changed from the single-Kaggle-source workflow

- `src/data/merge_sources.py` is new — combines Kaggle's Crack-removed
  output with RDD Dataset 11's raw export onto one fixed 4-class
  taxonomy (`Pothole, Manhole, Alligator Crack, Patch`), matching
  categories across sources by normalized name (so `"pothole"` from
  both sources collapses into one class, not two) and deduplicating
  near-identical images across sources via perceptual hashing — the
  same phash approach the original 3-Roboflow-dataset pipeline used.
- `scripts/inspect_duplicates.py` is back (was removed during the
  single-source pivot, since there was nothing to merge then) — same
  side-by-side review-image tool as before, now reading
  `data/merged/dedup_log.csv`.
- `config.yaml`: `classes` is now the 4-class taxonomy (was
  `{0: Pothole, 1: Manhole}`). `paths.data_filtered` is renamed
  `paths.data_kaggle_prepared` (`data/prepared/kaggle` — Kaggle's own
  Crack-removal output, an intermediate stage now, not the final one).
  New `paths.data_merged` (`data/merged`) is the final pre-split output,
  matching what `splitter.py` reads.
- `scripts/prepare_dataset.sh` now runs `kaggle_prepare` ->
  `merge_sources` -> dedup review -> `splitter`, instead of
  `kaggle_prepare` -> `splitter` directly.
- `requirements-track-a.txt` and `requirements.txt` both gained back
  `imagehash` (needed for the cross-source dedup step).
