# Dataset preparation — Google Colab / Google Drive

Track A merges two manually-downloaded sources: Kaggle "Road Damage"
(Rome + Sacrofano, Pothole/Manhole after Crack is dropped) and RDD
Dataset 11 (Roboflow, Pothole/Alligator Crack/Patch, all kept). See
`COLAB_SETUP_GUIDE.md` for the full Colab notebook walkthrough — this
file is the quick command reference.

## 1. Get both datasets onto Google Drive

```
My Drive/RoadDamageCV/data/raw/
├── kaggle_road_damage/
│   ├── images/
│   ├── labels/                  <- required: annotations_coco.json has no masks
│   └── annotations_coco.json
└── rdd_road_damage/
    ├── train/_annotations.coco.json (+ images)
    ├── valid/_annotations.coco.json (+ images)
    └── test/_annotations.coco.json (+ images)
```

Kaggle: download from Kaggle, unzip, upload `images/`, `labels/`, and
`annotations_coco.json` — `labels/` is required, since
`annotations_coco.json` ships bbox only (no `segmentation` key,
confirmed by inspecting a live annotation); `src/data/kaggle_prepare.py`
pulls each object's polygon from there.

RDD Dataset 11: on Roboflow, use **version v2 ("Trainvaltest", 616
images)** — not v3/v4, which have baked-in augmentation — and export as
**COCO Segmentation** (real polygon masks, no workaround needed). Upload
the export's `train/valid/test` structure as-is; `merge_sources.py`
finds every `_annotations.coco.json` recursively.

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
requires a Personal Access Token over HTTPS now. See
COLAB_SETUP_GUIDE.md Cell 2 for how to generate one.

Use `requirements-track-a.txt`, not `requirements-dev.txt` — the full
file pulls in torch/torchvision/mmdet (Track B/C's deps, 1.5+ GB) that
this dataset-prep workflow never imports.

## 3. Build the dataset (Crack removed -> merged -> dedup'd -> split)

```bash
!bash scripts/prepare_dataset.sh --full
```

Runs, in order:
1. `python -m src.data.kaggle_prepare` — attaches segmentation polygons
   from `labels/*.txt`, drops Crack, writes `data/prepared/kaggle/`.
2. `python -m src.data.merge_sources` — combines Kaggle's prepared
   output with RDD Dataset 11's raw export onto the fixed 4-class
   taxonomy (`Pothole, Manhole, Alligator Crack, Patch`), matching
   `Pothole` across both sources by name, deduplicating near-identical
   images across sources (Hamming distance ≤5), into `data/merged/`.
3. `python scripts/inspect_duplicates.py` — writes side-by-side
   dedup-review images to `outputs/dedup_review/` for you to check.
4. `python -m src.data.splitter` — stratified 70/15/15 split into
   `data/splits/`.
5. `python -m src.models.yolov11.training_cli --mode real --prepare-only`
   — writes real **polygon** (not bbox) YOLO-seg `labels/` next to each
   split's `images/`, plus `data/splits/dataset.yaml`, so Track B's
   YOLOv11-seg has a ready real-data conversion (previously only the
   stub dataset had this). Note: `src/data/coco_to_yolo.py` itself has
   no `__main__` entry point — `prepare_yolo_split_dataset()` is only
   invoked through this CLI's `--prepare-only` flag.
6. `python scripts/check_dataset_status.py` — reports every stage.

Do NOT skip step 1/2 by pointing the splitter directly at a raw
dataset — Crack needs removing and the two sources need merging first.

## 4. Verify and (optionally) record the traditional-CV baseline

```bash
!bash scripts/check_code.sh --track-a      # Track A subset, needs no data
!python scripts/check_dataset_status.py   # re-run anytime
!bash scripts/run_baseline_eval.sh         # baseline mAP -> outputs/reports/
```

## 5. Persist the result to Drive so teammates don't have to redo this

```bash
# See COLAB_SETUP_GUIDE.md Cell 8 for the exact code — syncs
# data/merged, data/splits, and outputs/dedup_review to
# RoadDamageCV/data/ and RoadDamageCV/dedup_review/ on Drive.
```

Once that's done, a teammate never needs to touch Kaggle/Roboflow or
run any of steps 1–4 themselves. Two cases:

- **Teammate also uses Colab**: they mount your (shared) Drive, clone
  the repo, copy `merged/`+`splits/` down to their own local disk, and
  train directly. See COLAB_SETUP_GUIDE.md section 3 for their exact cell.
- **Teammate trains on the HPC instead** (no Colab, no browser for an
  interactive Google sign-in): see section 6 below.

`dedup_review/` also lands directly on Drive so you (or anyone) can
eyeball the duplicate-removal decisions from the Drive web UI without
opening Colab at all.

## 6. Teammates on the HPC (not Colab)

`drive.mount()` only works inside Colab's runtime — it needs a live
browser to complete Google's OAuth consent flow, which an HPC login
node doesn't have. There's no way to establish a live "mount" there
(and no way for anyone else, including an AI assistant, to do that
mounting on a teammate's behalf — it requires their own interactive
Google sign-in). Instead, share the Drive folder as a public link and
download a one-time snapshot:

1. In Google Drive, right-click `RoadDamageCV/data/splits` -> Share ->
   "Anyone with the link" -> Viewer. Send the link to your teammate.
2. On the HPC, your teammate runs:
   ```bash
   bash scripts/hpc_fetch_dataset.sh <the link>
   ```
   This ensures a supported `gdown` is available, downloads the public
   Drive folder to a resumable staging directory, validates all three COCO
   splits, and only then replaces `data/splits/`. A failed transfer leaves
   the current dataset untouched and retains partial files; rerunning the
   same command continues that transfer. `config.yaml -> paths.data_splits`
   already points there, so their training script just works afterward.
3. Re-run step 2 any time you push a newer dataset to Drive — it's a
   fresh download each time, not a live sync, so re-running is how they
   pick up updates.

If `gdown` ever fails on Google's rate limits for a large folder (more
likely as the dataset grows), the fallback is `rclone` configured with
a Google Drive remote — more setup (one-time OAuth via `rclone config`,
done once on any machine with a browser, then the resulting config
copied to the HPC) but more reliable for large, repeated syncs.

## Notes

- `config.yaml` -> `paths.data_raw/data_kaggle_prepared/data_merged/data_splits`
  point at local paths relative to the repo root
  (`/content/Road-Damage-Computer-Vision/data/...` in Colab), never
  Drive directly. Training reads many small files per epoch; reading
  that over Drive's network-backed mount repeatedly would be much
  slower than copying it to local disk once per session (step 5 above).
- Colab sessions are ephemeral: anything written under `/content/` (not
  under `/content/drive/`) disappears when the runtime disconnects. Do
  step 5 before your session ends if you need the result later without
  re-running steps 1–4.
