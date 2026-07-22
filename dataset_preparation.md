# Dataset preparation — Google Colab / Google Drive

Track A now runs on a single, manually-downloaded Kaggle dataset instead
of the three Roboflow sources. See `COLAB_SETUP_GUIDE.md` for the full
Colab notebook walkthrough — this file is the quick command reference.

## 1. Get the dataset onto Google Drive

Download the Kaggle "Road Damage" dataset (Rome + Sacrofano, 2,009
images; classes Pothole / Crack / Manhole) yourself from Kaggle, unzip
it locally, and upload it into your Google Drive at:

```
My Drive/RoadDamageCV/data/raw/kaggle_road_damage/
├── images/                  <- all 2,009 .jpg files
├── labels/                  <- one .txt quad-polygon file per image
└── annotations_coco.json    <- COCO annotations (pixel bbox only, no masks)
```

You need `images/`, `labels/`, **and** `annotations_coco.json`.
`annotations_coco.json` ships bbox only — confirmed by inspecting a live
annotation (`{'id', 'image_id', 'category_id', 'bbox', 'area',
'iscrowd'}`, no `segmentation` key). Since this project needs instance
segmentation, `src/data/kaggle_prepare.py` pulls each object's 4-point
polygon from `labels/{image_stem}.txt` and attaches it as that
annotation's `segmentation`. `/labels-YOLO/` and the dataset's own
conversion scripts are not needed; this repo's `src/data/coco_to_yolo.py`
regenerates YOLO labels later from the filtered+segmented COCO JSON.

## 2. One-time environment setup (in a Colab cell)

```python
from google.colab import drive
drive.mount("/content/drive")

import getpass
token = getpass.getpass("GitHub PAT: ")  # see COLAB_SETUP_GUIDE.md to create one
!git clone https://{token}@github.com/Qyang04/Road-Damage-Computer-Vision.git
del token
%cd Road-Damage-Computer-Vision
!git checkout Track-A
!pip install -q -r requirements-track-a.txt
```

Plain `git clone https://github.com/...` fails in Colab with
`fatal: could not read Username for 'https://github.com'` — GitHub
requires a Personal Access Token over HTTPS now, and Colab has no
browser session for interactive login. See COLAB_SETUP_GUIDE.md Cell 2
for how to generate one and (optionally) store it in Colab's Secrets
panel instead of re-pasting it each session.

Use `requirements-track-a.txt`, not `requirements-dev.txt` — the full
file pulls in torch/torchvision/mmdet (Track B/C's deps, 1.5+ GB) that
this dataset-prep workflow never imports, and downgrading Colab's
preinstalled numpy/scipy for them triggers a wall of unrelated
`pip's dependency resolver...` conflict warnings (jax, gradio, shap,
etc. — harmless, but pointless to trigger here).

## 3. Build the dataset (remove Crack -> stratified split -> status report)

```bash
!bash scripts/prepare_dataset.sh --full
```

This runs, in order:
1. `python -m src.data.kaggle_prepare` — attaches segmentation polygons
   from `labels/*.txt`, drops every Crack annotation, remaps the
   surviving classes to `0: Pothole`, `1: Manhole`, copies images across
   to `data/filtered/`.
2. `python -m src.data.splitter` — stratified 70/15/15 split by each
   image's dominant class, seed 42, into `data/splits/`.
3. `python scripts/check_dataset_status.py` — reports raw / filtered /
   split counts and class balance.

Do NOT skip step 1 by pointing the splitter directly at the raw
dataset — the raw COCO JSON still has Crack annotations in it.

## 4. Verify and (optionally) record the traditional-CV baseline

```bash
!bash scripts/check_code.sh --track-a      # Track A subset (19 tests), needs no data
!python scripts/check_dataset_status.py   # re-run anytime
!bash scripts/run_baseline_eval.sh        # baseline mAP -> outputs/reports/
```

## 5. Persist the result to Drive so teammates don't have to redo this

```bash
# See COLAB_SETUP_GUIDE.md Cell 7 for the exact code — syncs
# data/filtered and data/splits to RoadDamageCV/data/ on Drive.
```

Once that's done, a teammate never needs to touch Kaggle or run any of
steps 1–3 themselves — they mount your (shared) Drive, clone the repo,
copy `filtered/`+`splits/` down to their own local disk, and train
directly. See COLAB_SETUP_GUIDE.md section 3 for their exact cell.

## Notes

- `config.yaml` -> `paths.data_raw/data_filtered/data_splits` point at
  `data/raw`, `data/filtered`, `data/splits` relative to the repo root —
  i.e. whatever's on local disk in the current Colab session
  (`/content/Road-Damage-Computer-Vision/data/...`), never Drive
  directly. Training reads many small files per epoch; reading that
  over Drive's network-backed mount repeatedly would be much slower
  than copying it to local disk once per session (step 5 above / Cell
  7-8 in COLAB_SETUP_GUIDE.md).
- Colab sessions are ephemeral: anything written under `/content/` (not
  under `/content/drive/`) disappears when the runtime disconnects. Do
  step 5 before your session ends if you need the result later without
  re-running step 3.
