# Track A on Google Colab — setup guide

This replaces the old HPC/Roboflow workflow. The dataset is now a single
Kaggle dataset (Rome + Sacrofano road damage, 2,009 images, classes
Pothole / Crack / Manhole) that you download manually and store on
Google Drive; Colab does the processing against it.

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
guide uses), and delete it. The only folder Drive needs going forward
is `RoadDamageCV/data/`, laid out in section 1 below.

## 1. Why Drive, and what goes where

Colab's local disk (`/content/...` outside `/content/drive/`) is wiped
every time the runtime recycles. Drive is the only thing that persists
across sessions, so:

- **Raw dataset** (the thing you can't regenerate) lives on Drive.
- **The git repo / code** is cloned fresh into `/content/` each session
  — it's cheap to re-clone, no need to keep it on Drive.
- **Derived data** (filtered COCO, splits) is *also* persisted to Drive,
  at the same canonical location — because your teammates need to just
  mount your Drive and train, not re-run the whole pipeline themselves.
  Cell 7 writes it there; Cell 8 shows how a teammate pulls it back down.

Drive mirrors the repo's own `data/` folder exactly, one canonical tree,
no separate `data_processed` name to keep track of:

```
RoadDamageCV/data/
├── raw/kaggle_road_damage/   <- source dataset (you upload this once)
├── filtered/                 <- output of kaggle_prepare.py (Cell 7 pushes this)
└── splits/                   <- output of splitter.py, ready to train against (Cell 7 pushes this)
```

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

### Cell 7 — persist the processed dataset back to Drive (you run this)

This is the step that lets teammates skip the whole pipeline. Run it
once after Cell 4 succeeds:

```python
import shutil
from pathlib import Path

drive_data = Path("/content/drive/MyDrive/RoadDamageCV/data")
local_data = Path("/content/Road-Damage-Computer-Vision/data")

for stage in ("filtered", "splits"):
    dest = drive_data / stage
    # Wipe the destination first — copytree(dirs_exist_ok=True) only
    # overwrites files with a matching path, it never deletes anything
    # already there. Without this, an old run's leftovers accumulate
    # forever alongside new output instead of being replaced by it.
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(local_data / stage, dest)
print("Synced data/filtered and data/splits to Drive.")
```

Only `filtered/` and `splits/` are pushed — `raw/kaggle_road_damage/`
already lives on Drive (you uploaded it once in section 1) and doesn't
change, so there's no need to re-upload ~2,000 images every time.

## 3. Teammates: mount your Drive, copy the processed data, train

This is the actual handoff — a teammate never needs to touch Kaggle,
run `kaggle_prepare`, or run `splitter` at all. They need read access
to your Drive folder (share `RoadDamageCV/` with them, or have them
copy it into their own Drive), then in their own Colab notebook:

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

for stage in ("filtered", "splits"):
    dest = local_data / stage
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(drive_data / stage, dest)
print("Copied filtered/splits from Drive -> local disk. Ready to train.")
```

That copy-to-local step matters: training reads the dataset once per
image per epoch, and Drive's mount is a network filesystem (FUSE) —
reading thousands of small files from it repeatedly for many epochs is
much slower than reading local disk. Copying once at the start of the
session (a few seconds for this dataset's size) avoids that entirely.

After that, `config.yaml -> paths.data_splits` (`data/splits`, relative
to the repo root) already points at the right place — whatever training
script they run (Track B's YOLOv11, Track C's Mask R-CNN) just works,
with no dataset setup of their own.

Because the pipeline is deterministic (seed 42), if a teammate ever
*does* want to regenerate it themselves instead of copying your
processed copy, they'd get byte-identical `filtered`/`splits` from the
same raw input — but that's a fallback, not the intended workflow.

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
