# Track A on Google Colab — setup guide

This replaces the old HPC/Roboflow workflow. The dataset is now a single
Kaggle dataset (Rome + Sacrofano road damage, 2,009 images, classes
Pothole / Crack / Manhole) that you download manually and store on
Google Drive; Colab does the processing against it.

## 1. Why Drive, and what goes where

Colab's local disk (`/content/...` outside `/content/drive/`) is wiped
every time the runtime recycles. Drive is the only thing that persists
across sessions, so:

- **Raw dataset** (the thing you can't regenerate) lives on Drive.
- **The git repo / code** is cloned fresh into `/content/` each session
  — it's cheap to re-clone, no need to keep it on Drive.
- **Derived data** (filtered COCO, splits) can go either way. Recommended:
  regenerate it each session from the raw copy on Drive (a few seconds
  for 2,009 images) rather than storing it on Drive too — keeps Drive
  usage small and avoids stale-split bugs if you re-run with a code
  change.

### Folder to create in Google Drive

In **My Drive**, create:

```
RoadDamageCV/
└── data/
    └── raw/
        └── kaggle_road_damage/
            ├── images/                  <- all 2,009 .jpg files, flat
            ├── labels/                  <- one .txt quad-polygon file per image
            └── annotations_coco.json    <- COCO bbox annotations from Kaggle
```

Download the dataset from Kaggle to your laptop, unzip it, and upload
`images/`, `labels/`, and `annotations_coco.json` into
`RoadDamageCV/data/raw/kaggle_road_damage/` via the Drive web UI or the
Drive desktop sync app.

**`labels/` is required, not optional**, despite the dataset's own README
listing it under "advanced usage": `annotations_coco.json` ships **bbox
only** — verified by inspecting a live annotation
(`{'id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd'}`, no
`segmentation` key at all). Since this project needs instance
segmentation, `src/data/kaggle_prepare.py` pulls the 4-point
quadrilateral polygon for each object from `labels/{image_stem}.txt` and
attaches it as that annotation's COCO `segmentation` field before
Crack-removal and splitting. Skip uploading `labels-YOLO/` and the
dataset's own conversion scripts — this repo regenerates YOLO labels
itself later (for Track B) from the filtered+segmented COCO JSON.

Note for the report: these are coarse 4-point quadrilateral masks, not
freeform pixel-accurate polygons — a reasonable approximation for the
roughly-convex Pothole and Manhole classes you're keeping, though it
would have under-fit Crack's thin, branching shape (one more reason
dropping Crack simplifies things).

If Drive's web upload is slow for ~2,000 files, zip `images/` before
uploading and unzip it in Colab instead (cell 3 below shows both paths).

## 2. Colab notebook — cells in order

Create a new notebook (colab.research.google.com -> New notebook) and
set **Runtime -> Change runtime type -> GPU** if you'll also be
training, not just preparing data.

### Cell 1 — mount Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

You'll get a browser auth popup the first time; approve it. After this,
`/content/drive/MyDrive/RoadDamageCV/...` is your Drive folder from
step 1.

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

Then, either paste it fresh each session via a hidden prompt:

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

...or store it once under Colab's **Secrets** panel (key icon in the
left sidebar) as e.g. `GITHUB_PAT`, then skip the prompt on every future
run:

```python
from google.colab import userdata
token = userdata.get("GITHUB_PAT")

%cd /content
!git clone https://{token}@github.com/Qyang04/Road-Damage-Computer-Vision.git
del token

%cd /content/Road-Damage-Computer-Vision
!git checkout Track-A
!pip install -q -r requirements-track-a.txt
```

Either way, the token only ever lives in Colab's runtime memory and the
git remote URL — it is never written to a file that gets committed, and
`del token` clears the Python variable once the clone is done. If a cell
does print the token by mistake (e.g. an error dump), revoke it on
GitHub and generate a new one — don't reuse it.

This installs `requirements-track-a.txt`, **not**
`requirements-dev.txt` — the full project's dependency file pulls in
torch, torchvision, ultralytics, and the mmdet/mmengine/openmim stack
for Tracks B/C, which is 1.5+ GB you don't need just to prepare the
dataset, and it downgrades Colab's preinstalled numpy/scipy/scikit-learn
enough to print a wall of `pip's dependency resolver...` conflict
warnings against unrelated preinstalled tools (jax, gradio, shap, etc.).
Those warnings are **harmless noise** if you do end up installing the
full file for another reason — nothing Track A imports is affected —
but `requirements-track-a.txt` avoids the whole problem and installs in
well under a minute since Colab already ships opencv/numpy/sklearn.

Only install `requirements-dev.txt` instead if you're also going to run
`bash scripts/check_code.sh` (the **full**, non `--track-a` suite) or
work on Track B/C/D code in the same session.

### Cell 3 — get the raw dataset from Drive into the repo's working copy

```python
import shutil
from pathlib import Path

drive_raw = Path("/content/drive/MyDrive/RoadDamageCV/data/raw/kaggle_road_damage")
local_raw = Path("/content/Road-Damage-Computer-Vision/data/raw/kaggle_road_damage")
local_raw.parent.mkdir(parents=True, exist_ok=True)

# Copying (not symlinking) onto local disk makes the thousands of small
# file reads during dedup/hash/copy steps fast — Drive-backed I/O for
# many small files is slow over FUSE.
if local_raw.exists():
    shutil.rmtree(local_raw)
shutil.copytree(drive_raw, local_raw)
print("Copied", sum(1 for _ in (local_raw / "images").glob("*")), "images")
```

If you uploaded a zip instead of a folder, replace the `copytree` call
with:

```python
!cp /content/drive/MyDrive/RoadDamageCV/data/raw/kaggle_road_damage.zip /content/
!unzip -q /content/kaggle_road_damage.zip -d /content/Road-Damage-Computer-Vision/data/raw/kaggle_road_damage
```

### Cell 4 — run the pipeline

```python
!bash scripts/prepare_dataset.sh --full
```

Expected output: a raw-stage report (2,009 images, 3 raw classes), then
"Removing Crack class..." with counts of dropped annotations and
kept-as-background images, then the 70/15/15 split report with
per-class counts for `Pothole` and `Manhole` only.

### Cell 5 — sanity-check the code (optional but recommended once)

```python
!bash scripts/check_code.sh --track-a
```

Should print `19 passed` (no data or GPU required — these run against
fabricated stub data). Use the plain `--track-a` form here, not the
full suite: the full suite also collects Track B/C/D tests that import
torch/fastapi, which aren't installed under `requirements-track-a.txt`
— that's fine, since this session is only preparing the dataset.

### Cell 6 — traditional-CV baseline (optional, Track A5)

```python
!bash scripts/run_baseline_eval.sh
```

Writes `outputs/reports/baseline_metrics.json`. Expect a very low mAP —
that's the intended result, demonstrating that classical CV (Otsu/Canny)
is inadequate for this task and motivating the learned models in
Tracks B/C.

### Cell 7 — persist results back to Drive before the session ends

Colab disconnects idle runtimes and wipes `/content/`. If you want to
keep the filtered/split dataset without re-running Cell 4 next time:

```python
import shutil

dest = "/content/drive/MyDrive/RoadDamageCV/data_processed"
# Wipe the destination first — copytree(dirs_exist_ok=True) only
# overwrites files with a matching path, it never deletes anything
# already there. Without this, an old pipeline run's leftovers (e.g.
# stale mithun_road_damage/road_damage_finder/merged folders from
# before the Kaggle-only pivot) sit forever alongside new output,
# silently mixing two different datasets.
shutil.rmtree(dest, ignore_errors=True)
shutil.copytree("/content/Road-Damage-Computer-Vision/data", dest)
```

(Kept separate from `data/raw/` on Drive so a bad re-run never
overwrites your only copy of the original download.)

## 3. Handing off to Tracks B/C in Colab

Whoever trains YOLOv11 or Mask R-CNN needs `data/splits/` in the same
session (or restored from `RoadDamageCV/data_processed/splits` on
Drive via the same copy pattern as Cell 7, reversed). Since Colab
sessions aren't shared, the practical handoff is: each teammate mounts
their own Drive, copies `RoadDamageCV/data/raw/kaggle_road_damage/` in,
and runs `bash scripts/prepare_dataset.sh --full` themselves — it's
deterministic (seed 42) so everyone gets byte-identical splits from the
same raw input.

## 4. What changed from the old (Roboflow/HPC) workflow

- `src/data/downloader.py` and `src/data/merger.py` are removed — no
  more downloading/merging three separate Roboflow projects.
- `src/data/kaggle_prepare.py` is new — it attaches segmentation polygons
  from `labels/*.txt` (the raw COCO JSON has none), removes the Crack
  class, and remaps `Pothole -> 0`, `Manhole -> 1`.
- `config.yaml` -> `classes` is now `{0: Pothole, 1: Manhole}` (was the
  10-class D-code taxonomy). `paths.data_merged` is renamed
  `paths.data_filtered` to match the new step's meaning.
- `scripts/download_datasets.sh` is removed; use
  `scripts/prepare_dataset.sh` instead.
- The traditional-CV baseline (`src/evaluation/metrics.py`) now scores
  only Pothole detections against Pothole ground truth — Crack
  detections from the CV heuristic are discarded since there is no
  ground-truth Crack class left to match them against.
