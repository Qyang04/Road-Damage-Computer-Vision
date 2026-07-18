# Road Damage Detection System — Implementation Plan

> **Project**: Dashcam-Based Road Damage Instance Segmentation with GPS Geotagging  
> **Purpose**: Development reference for Claude Code — read this file before writing any code  
> **Models**: YOLOv11-seg (primary) · Mask R-CNN via Detectron2 (secondary) · Traditional CV (baseline)  
> **Stack**: Python 3.11 · PyTorch · Ultralytics · Detectron2 · OpenCV · FastAPI · React + Leaflet

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Environment Setup](#2-environment-setup)
3. [Phase 1 — Dataset Preparation](#3-phase-1--dataset-preparation)
4. [Phase 2 — Traditional CV Baseline](#4-phase-2--traditional-cv-baseline)
5. [Phase 3 — YOLOv11-seg Training & Inference](#5-phase-3--yolov11-seg-training--inference)
6. [Phase 4 — Mask R-CNN Training & Inference](#6-phase-4--mask-r-cnn-training--inference)
7. [Phase 5 — GPS Geotagging & Severity Scoring](#7-phase-5--gps-geotagging--severity-scoring)
8. [Phase 6 — Evaluation & Model Selection](#8-phase-6--evaluation--model-selection)
9. [Phase 7 — Visualisation Dashboard](#9-phase-7--visualisation-dashboard)
10. [Phase 8 — End-to-End Inference Pipeline](#10-phase-8--end-to-end-inference-pipeline)
11. [Data Contracts & Schemas](#11-data-contracts--schemas)
12. [Configuration Reference](#12-configuration-reference)
13. [Key Constants & Parameters](#13-key-constants--parameters)
14. [Testing Strategy](#14-testing-strategy)

---

## 1. Project Structure

```
road-damage-detection/
│
├── IMPLEMENTATION_PLAN.md          ← this file
├── README.md
├── .env                            ← environment variables (never commit)
├── config.yaml                     ← all tunable parameters (single source of truth)
├── requirements.txt
├── requirements-dev.txt
│
├── data/
│   ├── raw/                        ← original Roboflow downloads (read-only)
│   │   ├── uag_road_damage/        ← dataset 1: 2,821 images
│   │   ├── mithun_road_damage/     ← dataset 2: 7,655 images (D00 only)
│   │   └── road_damage_finder/     ← dataset 3: 9,883 images (10 classes)
│   ├── merged/                     ← deduplicated, merged corpus
│   │   ├── images/
│   │   └── annotations/
│   │       └── instances.json      ← COCO JSON format
│   ├── splits/                     ← stratified 70/15/15 split
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── annotations.json
│   │   ├── val/
│   │   │   ├── images/
│   │   │   └── annotations.json
│   │   └── test/
│   │       ├── images/
│   │       └── annotations.json
│   └── dashcam/                    ← real-world evaluation footage
│       ├── videos/                 ← .mp4 dashcam recordings
│       └── gps_logs/               ← .csv GPS logs paired by filename
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── downloader.py           ← Roboflow API download + extract
│   │   ├── merger.py               ← dedup + merge 3 datasets → COCO JSON
│   │   ├── splitter.py             ← stratified train/val/test split
│   │   ├── preprocessor.py         ← frame extract, quality filter, resize, normalise
│   │   └── augmentor.py            ← albumentations augmentation pipeline
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline/
│   │   │   ├── __init__.py
│   │   │   └── traditional_cv.py   ← greyscale → Otsu → Canny → morphology → classify
│   │   ├── yolov11/
│   │   │   ├── __init__.py
│   │   │   ├── trainer.py          ← fine-tune YOLOv11-seg
│   │   │   └── predictor.py        ← per-frame inference → DetectionResult
│   │   └── maskrcnn/
│   │       ├── __init__.py
│   │       ├── trainer.py          ← Detectron2 fine-tune
│   │       └── predictor.py        ← per-frame inference → DetectionResult
│   │
│   ├── geotagging/
│   │   ├── __init__.py
│   │   ├── gps_parser.py           ← parse CSV GPS log
│   │   ├── interpolator.py         ← linear interp GPS → per-frame coords
│   │   ├── severity.py             ← proxy severity score computation
│   │   └── clusterer.py            ← spatial deduplication (10 m radius)
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py              ← mAP, mask IoU, F1, precision, recall, FPS
│   │   └── comparator.py           ← side-by-side model comparison + selection logic
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── video_pipeline.py       ← end-to-end: video + GPS → GeoJSON
│   │   └── batch_pipeline.py       ← batch folder of videos
│   │
│   └── api/
│       ├── __init__.py
│       ├── main.py                 ← FastAPI app entry point
│       ├── routers/
│       │   ├── upload.py           ← POST /upload/video + /upload/gps
│       │   ├── process.py          ← POST /process  (trigger pipeline)
│       │   ├── detections.py       ← GET  /detections (GeoJSON)
│       │   └── health.py           ← GET  /health
│       ├── schemas.py              ← Pydantic models
│       └── dependencies.py         ← shared model loader singleton
│
├── dashboard/                      ← React frontend
│   ├── package.json
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── MapView.jsx         ← Leaflet map with damage pins + heatmap
│   │   │   ├── DamageTable.jsx     ← sortable table of all detection records
│   │   │   ├── SeverityLegend.jsx
│   │   │   ├── PriorityQueue.jsx   ← top-N highest severity locations
│   │   │   └── UploadPanel.jsx     ← video + GPS upload UI
│   │   ├── hooks/
│   │   │   ├── useDetections.js    ← fetch GeoJSON from API
│   │   │   └── useUpload.js
│   │   └── utils/
│   │       └── severityColor.js    ← green/amber/red threshold logic
│   └── public/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_augmentation_preview.ipynb
│   ├── 03_yolov11_training.ipynb
│   ├── 04_maskrcnn_training.ipynb
│   ├── 05_evaluation_comparison.ipynb
│   └── 06_gps_sync_demo.ipynb
│
├── tests/
│   ├── test_preprocessor.py
│   ├── test_gps_interpolator.py
│   ├── test_severity.py
│   ├── test_clusterer.py
│   ├── test_merger.py
│   ├── test_splitter.py
│   ├── test_traditional_cv.py
│   └── test_api.py
│
├── scripts/
│   ├── download_datasets.sh        ← one-shot Roboflow download
│   ├── run_training_yolo.sh
│   ├── run_training_maskrcnn.sh
│   └── run_evaluation.sh
│
├── runs/                           ← training outputs (gitignored)
│   ├── yolov11/
│   └── maskrcnn/
│
└── outputs/                        ← inference outputs (gitignored)
    ├── detections/                 ← per-video GeoJSON files
    └── reports/                    ← evaluation CSVs and plots
```

---

## 2. Environment Setup

### 2.1 Python Environment

```bash
# Python 3.11 required (Detectron2 compatibility)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2.2 `requirements.txt`

```text
# Core
torch==2.3.0
torchvision==0.18.0
torchaudio==2.3.0

# Models
ultralytics==8.3.0                 # YOLOv11-seg
detectron2 @ git+https://github.com/facebookresearch/detectron2.git

# CV & data
opencv-python==4.10.0.84
Pillow==10.4.0
albumentations==1.4.10
imagehash==4.3.1                   # perceptual hashing for dedup
pycocotools==2.0.8                 # COCO JSON evaluation

# Geospatial
geopy==2.4.1                       # distance calculation for clustering
shapely==2.0.5

# Data handling
numpy==1.26.4
pandas==2.2.2
scipy==1.13.1                      # spatial KD-tree for clustering

# API
fastapi==0.111.0
uvicorn[standard]==0.30.1
python-multipart==0.0.9            # file upload support
pydantic==2.7.4

# Evaluation & visualisation
matplotlib==3.9.0
seaborn==0.13.2
scikit-learn==1.5.0                # classification_report, confusion matrix

# Utilities
pyyaml==6.0.1
tqdm==4.66.4
python-dotenv==1.0.1
roboflow==1.1.39                   # Roboflow dataset download API
```

### 2.3 GPU Check

```python
# Run this before anything else to confirm CUDA is available
import torch
print(torch.cuda.is_available())        # must be True for training
print(torch.cuda.get_device_name(0))
```

### 2.4 `config.yaml` (single source of truth)

```yaml
# ── Paths ─────────────────────────────────────────────────────────────────────
paths:
  data_raw:       data/raw
  data_merged:    data/merged
  data_splits:    data/splits
  dashcam_videos: data/dashcam/videos
  gps_logs:       data/dashcam/gps_logs
  runs:           runs
  outputs:        outputs

# ── Dataset ───────────────────────────────────────────────────────────────────
dataset:
  roboflow_workspace_uag:     uag-da43f
  roboflow_project_uag:       road-damage-tmjyb
  roboflow_version_uag:       4

  roboflow_workspace_mithun:  mithunjayakumar
  roboflow_project_mithun:    road-damage-yeyxs
  roboflow_version_mithun:    1

  roboflow_workspace_finder:  personal-workspace-yfzt2
  roboflow_project_finder:    road-damage-finder
  roboflow_version_finder:    1

  train_ratio: 0.70
  val_ratio:   0.15
  test_ratio:  0.15
  random_seed: 42

# ── Class mapping ─────────────────────────────────────────────────────────────
# Unified class IDs across all three datasets
classes:
  0:  D00   # Longitudinal crack
  1:  D01   # Longitudinal construction joint
  2:  D0w0  # Longitudinal crack (wide)
  3:  D10   # Transverse crack
  4:  D11   # Transverse construction joint
  5:  D20   # Alligator crack
  6:  D40   # Pothole
  7:  D43   # Cross-walk blur
  8:  D44   # White line blur
  9:  D50   # Manhole cover / utility access

# ── Preprocessing ─────────────────────────────────────────────────────────────
preprocessing:
  input_size:       640              # pixels (square)
  frame_sample_fps: 5               # extract every Nth frame from video
  laplacian_threshold: 100          # below = blurry, discard
  imagenet_mean:    [0.485, 0.456, 0.406]
  imagenet_std:     [0.229, 0.224, 0.225]

# ── Augmentation (training split only) ────────────────────────────────────────
augmentation:
  horizontal_flip_prob: 0.5
  rotation_limit:       15          # degrees ±
  brightness_limit:     0.3         # ±30%
  contrast_limit:       0.3
  mosaic_prob:          0.5
  random_crop_scale:    [0.5, 1.0]

# ── YOLOv11 Training ──────────────────────────────────────────────────────────
yolov11:
  model_variant:  yolo11m-seg       # n/s/m/l/x variants
  pretrained:     true              # start from COCO weights
  epochs:         50
  batch_size:     16
  imgsz:          640
  lr0:            0.001             # stable AdamW fine-tuning rate after B4 attempt 1
  lrf:            0.01              # final lr = lr0 * lrf
  optimizer:      AdamW
  cos_lr:         true              # cosine LR scheduler
  warmup_epochs:  3
  patience:       10                # early stopping patience
  iou_threshold:  0.5               # NMS IoU
  conf_threshold: 0.25              # confidence threshold at inference
  workers:        8
  device:         0                 # GPU index; 'cpu' for CPU

# ── Mask R-CNN Training ───────────────────────────────────────────────────────
maskrcnn:
  backbone:       resnet50          # resnet50 or resnet101
  pretrained:     true              # COCO weights via Detectron2 model zoo
  # Phase 1: backbone frozen
  phase1_iterations: 5000
  phase1_lr:      0.001
  # Phase 2: all layers unfrozen
  phase2_iterations: 20000
  phase2_lr:      0.001
  momentum:       0.9
  weight_decay:   0.0001
  batch_size:     4                 # Mask R-CNN is memory-heavy
  roi_heads_batch: 512
  nms_threshold:  0.5
  score_threshold: 0.05
  workers:        4
  device:         0

# ── Geotagging ────────────────────────────────────────────────────────────────
geotagging:
  cluster_radius_m: 10              # spatial dedup radius in metres
  severity_low_threshold:  0.33    # below → LOW (green)
  severity_high_threshold: 0.66    # above → HIGH (red)

# ── Traditional CV Baseline ───────────────────────────────────────────────────
traditional_cv:
  gaussian_kernel: 5
  otsu_fallback_block_size: 51     # adaptive threshold block when Otsu fails
  canny_low_ratio:  0.33
  canny_high_ratio: 0.66
  morph_kernel:     3
  min_crack_aspect_ratio: 3.0      # width/height > this → crack
  max_crack_area:   5000           # pixels
  min_pothole_area: 2000           # pixels
  max_pothole_aspect_ratio: 2.0

# ── API ───────────────────────────────────────────────────────────────────────
api:
  host: 0.0.0.0
  port: 8000
  max_upload_size_mb: 500

# ── Dashboard ─────────────────────────────────────────────────────────────────
dashboard:
  api_base_url: http://localhost:8000
  default_map_center: [3.1390, 101.6869]   # Kuala Lumpur
  default_zoom: 13
```

---

## 3. Phase 1 — Dataset Preparation

### 3.1 Download Datasets from Roboflow

**File**: `src/data/downloader.py`

```python
"""
Downloads all three Roboflow datasets in COCO segmentation format.
Requires ROBOFLOW_API_KEY in environment / .env file.
"""
import os
from roboflow import Roboflow
import yaml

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
```

**Usage**:
```bash
ROBOFLOW_API_KEY=your_key python -c "
from src.data.downloader import download_all
import yaml
cfg = yaml.safe_load(open('config.yaml'))
download_all(cfg, 'YOUR_API_KEY', 'data/raw')
"
```

### 3.2 Merge & Deduplicate

**File**: `src/data/merger.py`

**What to implement**:
1. Walk all three raw dataset directories, collect all image paths and their COCO annotation entries
2. Normalise class IDs to the unified 10-class mapping defined in `config.yaml → classes`
   - Each source dataset may use different integer IDs for the same damage type; map by category name string
3. Compute perceptual hash (`imagehash.phash`) for every image
4. Deduplicate: if two images across datasets have Hamming distance ≤ 10, keep only one
5. Write merged `data/merged/annotations/instances.json` in standard COCO format
6. Copy (or symlink) images to `data/merged/images/`

**Key COCO JSON structure**:
```python
merged_coco = {
    "info": {"description": "Merged road damage dataset"},
    "categories": [
        {"id": 0, "name": "D00", "supercategory": "crack"},
        {"id": 1, "name": "D01", "supercategory": "crack"},
        # ... all 10 classes per config.yaml
    ],
    "images": [...],       # list of image dicts with id, file_name, width, height
    "annotations": [...],  # list of annotation dicts with id, image_id, category_id,
                           # segmentation (polygon), bbox, area, iscrowd
}
```

**Important**: Annotation `segmentation` field must remain as polygon coordinates `[[x1,y1,x2,y2,...]]` — do not convert to RLE at this stage.

### 3.3 Stratified Train / Val / Test Split

**File**: `src/data/splitter.py`

**What to implement**:
1. Load merged COCO JSON
2. Group `image_id`s by dominant class (the class with the most annotations in that image)
3. Apply `sklearn.model_selection.StratifiedShuffleSplit` with ratios 70/15/15 and `random_seed = 42`
4. Write three separate COCO JSONs: `data/splits/train/annotations.json`, `val/`, `test/`
5. Copy images to respective split folders (or use symlinks to save disk space)
6. Print class distribution per split to verify balance

**Validation check**: Assert that no `image_id` appears in more than one split.

### 3.4 Preprocessing & Augmentation

**File**: `src/data/preprocessor.py`

```python
import cv2
import numpy as np

LAPLACIAN_THRESHOLD = 100   # from config

def is_blurry(frame: np.ndarray) -> bool:
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(grey, cv2.CV_64F).var() < LAPLACIAN_THRESHOLD

def letterbox_resize(frame: np.ndarray, target: int = 640) -> np.ndarray:
    """Resize with aspect-ratio-preserving padding (grey letterbox)."""
    h, w = frame.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)   # grey fill
    pad_top  = (target - new_h) // 2
    pad_left = (target - new_w) // 2
    canvas[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized
    return canvas

def normalise(frame: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 to normalised float32 RGB tensor (H,W,C)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    return (rgb - mean) / std
```

**File**: `src/data/augmentor.py`  
Use `albumentations` to build the training augmentation pipeline:

```python
import albumentations as A

def get_train_transform(input_size: int = 640):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.RandomResizedCrop(height=input_size, width=input_size,
                            scale=(0.5, 1.0), p=0.3),
        # Mosaic is handled natively by Ultralytics YOLOv11 trainer;
        # implement manually for Mask R-CNN DatasetMapper
    ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']),
       keypoint_params=None)
    # NOTE: albumentations automatically transforms polygon masks
    # when using A.Compose with is_check_shapes=False and mask inputs
```

---

## 4. Phase 2 — Traditional CV Baseline

**File**: `src/models/baseline/traditional_cv.py`

### 4.1 Implementation

```python
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List

@dataclass
class TraditionalDetection:
    bbox: tuple          # (x, y, w, h) in pixels
    class_name: str      # "crack" or "pothole"
    aspect_ratio: float
    area: int            # pixel count

def detect(frame_bgr: np.ndarray, config: dict) -> List[TraditionalDetection]:
    cfg = config["traditional_cv"]
    
    # Step 1: Greyscale + Gaussian blur
    grey  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(grey, (cfg["gaussian_kernel"],) * 2, 0)
    
    # Step 2: Otsu thresholding (fallback: adaptive)
    _, binary = cv2.threshold(blur, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if binary.sum() / binary.size > 0.5:   # Otsu failed (mostly dark frame)
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, cfg["otsu_fallback_block_size"], 2
        )
    
    # Step 3: Canny edge detection with adaptive thresholds
    median  = np.median(blur)
    low_t   = int(max(0, cfg["canny_low_ratio"]  * median))
    high_t  = int(min(255, cfg["canny_high_ratio"] * median))
    edges   = cv2.Canny(blur, low_t, high_t)
    
    # Step 4: Morphological closing (dilation then erosion)
    kernel  = np.ones((cfg["morph_kernel"],) * 2, np.uint8)
    closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Step 5: Connected component labelling
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    
    detections = []
    for i in range(1, n_labels):   # skip background label 0
        x, y, w, h, area = stats[i]
        if area < 200:             # noise filter
            continue
        ar = w / max(h, 1)
        # Step 6: Rule-based classification
        if ar > cfg["min_crack_aspect_ratio"] and area < cfg["max_crack_area"]:
            cls = "crack"
        elif ar < cfg["max_pothole_aspect_ratio"] and area > cfg["min_pothole_area"]:
            cls = "pothole"
        else:
            continue               # ambiguous — skip
        detections.append(TraditionalDetection(
            bbox=(x, y, w, h), class_name=cls,
            aspect_ratio=ar, area=int(area)
        ))
    return detections
```

### 4.2 Evaluation Wrapper

Wrap `detect()` in `src/evaluation/metrics.py` to compute precision, recall, F1, and IoU against COCO ground-truth annotations from the test split.  
Use `pycocotools.coco.COCO` and `pycocotools.cocoeval.COCOeval` — convert `TraditionalDetection` outputs to COCO result format (list of dicts with `image_id`, `category_id`, `bbox`, `score`).

---

## 5. Phase 3 — YOLOv11-seg Training & Inference

### 5.1 Convert Split Annotations to YOLO Format

YOLOv11 expects annotations in YOLO segmentation format (`.txt` files), not COCO JSON.  
Ultralytics provides a conversion utility — use it, or implement manually:

```
# YOLO segmentation label format (one file per image):
# <class_id> <x1_norm> <y1_norm> <x2_norm> <y2_norm> ...
# Coordinates normalised to [0, 1] by image width/height
# One line per instance
```

**File**: `src/data/coco_to_yolo.py`  
Convert `data/splits/{train,val,test}/annotations.json` → `.txt` label files alongside images.  
Also generate the `dataset.yaml` file that Ultralytics requires:

```yaml
# data/splits/dataset.yaml  (auto-generated)
path: /absolute/path/to/data/splits
train: train/images
val:   val/images
test:  test/images
nc: 10
names: [D00, D01, D0w0, D10, D11, D20, D40, D43, D44, D50]
```

### 5.2 Training

**File**: `src/models/yolov11/trainer.py`

```python
from ultralytics import YOLO

def train(config: dict):
    yolo_cfg = config["yolov11"]
    model = YOLO(f"{yolo_cfg['model_variant']}.pt")   # downloads COCO pretrained weights
    
    results = model.train(
        data   = "data/splits/dataset.yaml",
        epochs = yolo_cfg["epochs"],
        imgsz  = yolo_cfg["imgsz"],
        batch  = yolo_cfg["batch_size"],
        lr0    = yolo_cfg["lr0"],
        lrf    = yolo_cfg["lrf"],
        optimizer = yolo_cfg["optimizer"],
        cos_lr = yolo_cfg["cos_lr"],
        warmup_epochs = yolo_cfg["warmup_epochs"],
        patience = yolo_cfg["patience"],
        iou    = yolo_cfg["iou_threshold"],
        device = yolo_cfg["device"],
        project = "runs/yolov11",
        name   = "road_damage_seg",
        save   = True,
        plots  = True,
        task   = "segment",
    )
    return results
```

**Training output**: best weights saved to `runs/yolov11/road_damage_seg/weights/best.pt`

### 5.3 Inference / Predictor

**File**: `src/models/yolov11/predictor.py`

```python
from ultralytics import YOLO
import numpy as np
from src.geotagging.severity import compute_severity
from src.pipeline.schemas import DetectionResult

class YOLOv11Predictor:
    def __init__(self, weights_path: str, config: dict):
        self.model = YOLO(weights_path)
        self.conf  = config["yolov11"]["conf_threshold"]
        self.iou   = config["yolov11"]["iou_threshold"]
        self.class_names = list(config["classes"].values())
    
    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        results = self.model.predict(
            source = frame_bgr,
            conf   = self.conf,
            iou    = self.iou,
            task   = "segment",
            verbose= False,
        )[0]
        
        detections = []
        if results.masks is None:
            return detections
        
        for i, (box, mask, cls_id, conf) in enumerate(zip(
            results.boxes.xyxy.cpu().numpy(),
            results.masks.data.cpu().numpy(),
            results.boxes.cls.cpu().numpy().astype(int),
            results.boxes.conf.cpu().numpy(),
        )):
            x1, y1, x2, y2 = box
            mask_area  = int(mask.sum())           # pixel count of mask
            mask_binary = (mask > 0.5).astype(np.uint8)
            severity   = compute_severity(mask_area, float(conf),
                                          frame_bgr.shape[:2])
            detections.append(DetectionResult(
                bbox       = (float(x1), float(y1), float(x2), float(y2)),
                class_id   = int(cls_id),
                class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else "unknown",
                confidence = float(conf),
                mask_area  = mask_area,
                mask       = mask_binary,
                severity   = severity,
            ))
        return detections
```

---

## 6. Phase 4 — Mask R-CNN Training & Inference

### 6.1 Detectron2 Setup

Mask R-CNN is implemented via Facebook's Detectron2. The COCO JSON split files from Phase 1 are directly compatible.

**File**: `src/models/maskrcnn/trainer.py`

```python
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data.datasets import register_coco_instances
import os

def setup_cfg(config: dict, phase: int = 1) -> "CfgNode":
    """
    phase=1: backbone frozen (RPN + heads adapt)
    phase=2: all layers unfrozen (joint fine-tuning)
    """
    mc = config["maskrcnn"]
    register_coco_instances(
        "road_damage_train", {},
        "data/splits/train/annotations.json", "data/splits/train/images"
    )
    register_coco_instances(
        "road_damage_val", {},
        "data/splits/val/annotations.json",   "data/splits/val/images"
    )

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        if mc["backbone"] == "resnet50" else
        "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"
    ))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    cfg.DATASETS.TRAIN      = ("road_damage_train",)
    cfg.DATASETS.TEST       = ("road_damage_val",)
    cfg.DATALOADER.NUM_WORKERS = mc["workers"]
    cfg.SOLVER.IMS_PER_BATCH   = mc["batch_size"]
    cfg.SOLVER.BASE_LR         = mc[f"phase{phase}_lr"]
    cfg.SOLVER.MAX_ITER        = mc[f"phase{phase}_iterations"]
    cfg.SOLVER.MOMENTUM        = mc["momentum"]
    cfg.SOLVER.WEIGHT_DECAY    = mc["weight_decay"]
    # Preserve the same 640 x 640 evaluation resolution used by YOLOv11-seg.
    cfg.INPUT.MIN_SIZE_TRAIN    = (config["preprocessing"]["input_size"],)
    cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING = "choice"
    cfg.INPUT.MAX_SIZE_TRAIN    = config["preprocessing"]["input_size"]
    cfg.INPUT.MIN_SIZE_TEST     = config["preprocessing"]["input_size"]
    cfg.INPUT.MAX_SIZE_TEST     = config["preprocessing"]["input_size"]
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = mc["roi_heads_batch"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES  = 10       # unified 10-class taxonomy
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = mc["score_threshold"]
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = mc["nms_threshold"]
    cfg.TEST.DETECTIONS_PER_IMAGE    = 100
    cfg.OUTPUT_DIR = f"runs/maskrcnn/phase{phase}"
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # Phase 1: freeze backbone
    if phase == 1:
        cfg.MODEL.BACKBONE.FREEZE_AT = 4   # freeze all ResNet stages
    else:
        cfg.MODEL.BACKBONE.FREEZE_AT = 0   # unfreeze all

    return cfg

def train(config: dict):
    # Phase 1
    cfg1 = setup_cfg(config, phase=1)
    trainer1 = DefaultTrainer(cfg1)
    trainer1.resume_or_load(resume=False)
    trainer1.train()

    # Phase 2: load phase-1 weights
    cfg2 = setup_cfg(config, phase=2)
    cfg2.MODEL.WEIGHTS = os.path.join(cfg1.OUTPUT_DIR, "model_final.pth")
    trainer2 = DefaultTrainer(cfg2)
    trainer2.resume_or_load(resume=False)
    trainer2.train()
```

### 6.2 Mask R-CNN Predictor

**File**: `src/models/maskrcnn/predictor.py`

```python
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
import numpy as np
import torch
from src.geotagging.severity import compute_severity
from src.pipeline.schemas import DetectionResult

class MaskRCNNPredictor:
    def __init__(self, weights_path: str, cfg):
        cfg.MODEL.WEIGHTS = weights_path
        self.predictor    = DefaultPredictor(cfg)
        self.class_names  = [...]  # from config.yaml classes

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        outputs   = self.predictor(frame_bgr)
        instances = outputs["instances"].to("cpu")
        
        if len(instances) == 0:
            return []
        
        boxes   = instances.pred_boxes.tensor.numpy()    # (N,4) xyxy
        scores  = instances.scores.numpy()               # (N,)
        classes = instances.pred_classes.numpy()         # (N,)
        masks   = instances.pred_masks.numpy()           # (N,H,W) bool

        detections = []
        for i in range(len(instances)):
            mask_area = int(masks[i].sum())
            severity  = compute_severity(mask_area, float(scores[i]),
                                         frame_bgr.shape[:2])
            x1, y1, x2, y2 = boxes[i]
            detections.append(DetectionResult(
                bbox       = (float(x1), float(y1), float(x2), float(y2)),
                class_id   = int(classes[i]),
                class_name = self.class_names[int(classes[i])],
                confidence = float(scores[i]),
                mask_area  = mask_area,
                mask       = masks[i].astype(np.uint8),
                severity   = severity,
            ))
        return detections
```

---

## 7. Phase 5 — GPS Geotagging & Severity Scoring

### 7.1 GPS Log Format

The GPS log is a CSV file with the same base filename as the video:

```
# gps_logs/drive_001.csv
timestamp_ms,latitude,longitude,altitude_m,speed_kmh
0,3.139000,101.686900,42.0,0.0
1000,3.139012,101.686920,42.1,15.3
2000,3.139025,101.686945,42.1,15.5
...
```

`timestamp_ms` is milliseconds from video start (matching video PTS timestamps).

### 7.2 GPS Parser

**File**: `src/geotagging/gps_parser.py`

```python
import pandas as pd
from pathlib import Path

def parse_gps_log(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"timestamp_ms", "latitude", "longitude"}
    assert required.issubset(df.columns), f"GPS log missing columns: {required - set(df.columns)}"
    df = df.sort_values("timestamp_ms").reset_index(drop=True)
    return df
```

### 7.3 GPS Interpolator

**File**: `src/geotagging/interpolator.py`

```python
import numpy as np
import pandas as pd

def interpolate_gps(gps_df: pd.DataFrame, frame_timestamp_ms: float) -> tuple[float, float]:
    """
    Linearly interpolate (lat, lon) for a given video frame timestamp.
    
    Args:
        gps_df: parsed GPS DataFrame sorted by timestamp_ms
        frame_timestamp_ms: PTS timestamp of the video frame in milliseconds
    
    Returns:
        (latitude, longitude) tuple
    """
    ts  = gps_df["timestamp_ms"].values
    lat = gps_df["latitude"].values
    lon = gps_df["longitude"].values
    
    # Clamp to GPS log bounds
    frame_ts = np.clip(frame_timestamp_ms, ts[0], ts[-1])
    
    interp_lat = np.interp(frame_ts, ts, lat)
    interp_lon = np.interp(frame_ts, ts, lon)
    return float(interp_lat), float(interp_lon)
```

### 7.4 Severity Scoring

**File**: `src/geotagging/severity.py`

```python
def compute_severity(
    mask_area_px: int,
    confidence: float,
    frame_shape: tuple[int, int],   # (height, width)
    low_threshold: float = 0.33,
    high_threshold: float = 0.66,
) -> dict:
    """
    Proxy severity score = (mask_area / total_frame_area) * confidence
    Normalised to [0, 1].
    
    Returns:
        {
            "score": float,          # 0.0 – 1.0
            "label": str,            # "LOW" | "MEDIUM" | "HIGH"
            "colour": str,           # "#2ecc71" | "#f39c12" | "#e74c3c"
        }
    """
    h, w     = frame_shape
    max_area = h * w
    raw      = (mask_area_px / max_area) * confidence   # in [0, 1]
    score    = float(np.clip(raw * 5, 0, 1))             # amplify small areas

    if score < low_threshold:
        label, colour = "LOW",    "#2ecc71"
    elif score < high_threshold:
        label, colour = "MEDIUM", "#f39c12"
    else:
        label, colour = "HIGH",   "#e74c3c"
    
    return {"score": round(score, 4), "label": label, "colour": colour}
```

### 7.5 Spatial Clusterer

**File**: `src/geotagging/clusterer.py`

```python
from scipy.spatial import cKDTree
import numpy as np
from geopy.distance import geodesic

CLUSTER_RADIUS_M = 10   # from config

def cluster_detections(records: list[dict], radius_m: float = CLUSTER_RADIUS_M) -> list[dict]:
    """
    Merge detections within radius_m of each other.
    Keep only the highest-severity record per cluster.
    
    Each record must have: {"lat": float, "lon": float, "severity": {"score": float}, ...}
    """
    if not records:
        return []
    
    coords = np.array([[r["lat"], r["lon"]] for r in records])
    # Convert degrees to approximate metres (rough, good enough for 10 m radius)
    coords_m = coords * np.array([111_320, 111_320 * np.cos(np.radians(coords[:, 0].mean()))])
    
    tree    = cKDTree(coords_m)
    visited = [False] * len(records)
    clusters = []
    
    for i, record in enumerate(records):
        if visited[i]:
            continue
        radius_deg = radius_m / 111_320
        neighbours = tree.query_ball_point(coords_m[i], r=radius_m)
        best_idx   = max(neighbours, key=lambda j: records[j]["severity"]["score"])
        clusters.append(records[best_idx])
        for j in neighbours:
            visited[j] = True
    
    return clusters
```

---

## 8. Phase 6 — Evaluation & Model Selection

### 8.1 Metrics

**File**: `src/evaluation/metrics.py`

Implement the following metrics using `pycocotools`:

| Metric | How to compute |
|---|---|
| `mAP@IoU0.5` | `COCOeval(iouType='segm').eval` at IoU=0.5 |
| `mAP@IoU0.5:0.95` | `COCOeval` default COCO metric |
| `Mask IoU` | Mean mask IoU across one-to-one, same-class true-positive matches at mask IoU ≥ 0.50 |
| `Precision` | Micro-averaged TP / (TP + FP), using one-to-one same-class mask matching at IoU ≥ 0.50 |
| `Recall` | Micro-averaged TP / (TP + FN), using the same matching rule |
| `F1-score` | 2 × P × R / (P + R), from the micro-averaged precision and recall |
| `FPS` | `1 / mean_inference_time_per_frame` (GPU, batch=1) |
| `Per-class AP` | `COCOeval.eval['precision']` sliced by class |

Mask AP is the principal confidence-ranking comparison. Precision, recall, F1,
mean mask IoU, and throughput are operating-point measures and must be reported
with each model's configured inference thresholds. The different YOLOv11-seg
and Mask R-CNN score thresholds are not evidence of identical confidence
calibration.

```python
import time
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_model(predictor, test_split_dir: str, gt_json: str) -> dict:
    coco_gt   = COCO(gt_json)
    coco_dt_list = []
    inference_times = []
    
    for img_info in coco_gt.loadImgs(coco_gt.getImgIds()):
        frame = cv2.imread(f"{test_split_dir}/images/{img_info['file_name']}")
        t0    = time.perf_counter()
        dets  = predictor.predict_frame(frame)
        inference_times.append(time.perf_counter() - t0)
        
        for det in dets:
            coco_dt_list.append({
                "image_id":    img_info["id"],
                "category_id": det.class_id,
                "bbox":        xyxy_to_xywh(det.bbox),
                "score":       det.confidence,
                "segmentation": mask_to_rle(det.mask),  # use pycocotools.mask.encode
            })
    
    coco_dt  = coco_gt.loadRes(coco_dt_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    return {
        "mAP_50":    coco_eval.stats[1],   # AP at IoU=0.50
        "mAP_50_95": coco_eval.stats[0],   # AP at IoU=0.50:0.95
        "fps":        1 / np.mean(inference_times),
        "mean_inference_ms": np.mean(inference_times) * 1000,
    }
```

### 8.2 Model Selection Logic

**File**: `src/evaluation/comparator.py`

```python
def select_model(yolo_metrics: dict, maskrcnn_metrics: dict) -> str:
    """
    Selection rule (from methodology Section 3.4.4):
    - If YOLO mask mAP@0.5 is within 5 pp of Mask R-CNN AND YOLO FPS >= 30
      → select YOLO
    - Otherwise → select Mask R-CNN
    """
    ap50_diff = maskrcnn_metrics["mAP_50"] - yolo_metrics["mAP_50"]
    yolo_fps = yolo_metrics["fps"]
    
    if ap50_diff <= 0.05 and yolo_fps >= 30:
        winner = "YOLOv11-seg"
        reason = f"YOLO within 5pp mask AP50 gap ({ap50_diff:.3f}) and {yolo_fps:.1f} FPS ≥ 30"
    else:
        winner = "Mask R-CNN"
        reason = (
            f"YOLO does not satisfy the combined mask AP50/FPS rule "
            f"(Mask R-CNN minus YOLO AP50 = {ap50_diff:.3f}, YOLO FPS = {yolo_fps:.1f})"
        )
    
    print(f"\n[MODEL SELECTION] Winner: {winner}")
    print(f"  Reason: {reason}")
    print(f"  YOLOv11  — mAP@0.5: {yolo_metrics['mAP_50']:.3f}  FPS: {yolo_metrics['fps']:.1f}")
    print(f"  MaskRCNN — mAP@0.5: {maskrcnn_metrics['mAP_50']:.3f}  FPS: {maskrcnn_metrics['fps']:.1f}")
    return winner
```

---

## 9. Phase 7 — Visualisation Dashboard

### 9.1 Backend API

**File**: `src/api/main.py`

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routers import upload, process, detections, health

app = FastAPI(title="Road Damage Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],   # Vite dev server
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router,     tags=["health"])
app.include_router(upload.router,     prefix="/upload",     tags=["upload"])
app.include_router(process.router,    prefix="/process",    tags=["process"])
app.include_router(detections.router, prefix="/detections", tags=["detections"])
```

**Endpoints to implement**:

| Method | Path | Description |
|---|---|---|
| `GET`  | `/health` | Returns `{"status": "ok", "model": "YOLOv11-seg"}` |
| `POST` | `/upload/video` | Upload MP4 dashcam file; returns `job_id` |
| `POST` | `/upload/gps` | Upload GPS CSV matched to video by filename |
| `POST` | `/process/{job_id}` | Trigger end-to-end pipeline; returns async job status |
| `GET`  | `/detections/{job_id}` | Returns GeoJSON FeatureCollection of all detections |
| `GET`  | `/detections/{job_id}/summary` | Returns class counts and severity histogram |

**GeoJSON output format** (per detection):
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": { "type": "Point", "coordinates": [101.6869, 3.1390] },
      "properties": {
        "id":          "det_001",
        "frame_id":    42,
        "timestamp_ms": 8400,
        "class_id":    6,
        "class_name":  "D40",
        "confidence":  0.87,
        "mask_area":   3452,
        "severity":    { "score": 0.71, "label": "HIGH", "colour": "#e74c3c" },
        "bbox":        [120.5, 88.2, 340.1, 210.4]
      }
    }
  ]
}
```

**File**: `src/api/schemas.py`

```python
from pydantic import BaseModel
from typing import Optional

class DetectionResult(BaseModel):
    id:           str
    frame_id:     int
    timestamp_ms: float
    lat:          float
    lon:          float
    class_id:     int
    class_name:   str
    confidence:   float
    mask_area:    int
    severity:     dict          # {"score": float, "label": str, "colour": str}
    bbox:         list[float]   # [x1, y1, x2, y2]

class JobStatus(BaseModel):
    job_id:    str
    status:    str              # "pending" | "processing" | "done" | "failed"
    progress:  Optional[float]  # 0.0 – 1.0
    error:     Optional[str]
```

### 9.2 Frontend Dashboard

**Stack**: React 18 + Vite + Leaflet.js + Tailwind CSS

**File**: `dashboard/src/components/MapView.jsx`

Key implementation details:
- Use `react-leaflet` for the map
- Render each detection as a `CircleMarker` coloured by `severity.colour`
- Use `leaflet.heat` plugin for the heatmap overlay toggle
- On marker click, show a popup with: class name, confidence, severity label, mask area (px²), GPS coords

**File**: `dashboard/src/components/DamageTable.jsx`
- Sortable columns: class, severity score, confidence, location (lat/lon)
- Filter by class and severity label
- Export button → downloads GeoJSON

**File**: `dashboard/src/components/PriorityQueue.jsx`
- Top-20 highest severity detections, ranked descending
- Each row links to the map pin location (fly-to on click)

**File**: `dashboard/src/utils/severityColor.js`
```javascript
export const severityColor = (score) => {
  if (score < 0.33) return '#2ecc71';   // green  — LOW
  if (score < 0.66) return '#f39c12';   // amber  — MEDIUM
  return '#e74c3c';                      // red    — HIGH
};
```

**Run dashboard**:
```bash
cd dashboard
npm install
npm run dev     # http://localhost:5173
```

---

## 10. Phase 8 — End-to-End Inference Pipeline

**File**: `src/pipeline/video_pipeline.py`

```python
import cv2
import json
import uuid
from pathlib import Path
from tqdm import tqdm
from src.data.preprocessor import is_blurry, letterbox_resize
from src.geotagging.gps_parser import parse_gps_log
from src.geotagging.interpolator import interpolate_gps
from src.geotagging.clusterer import cluster_detections

def run_pipeline(
    video_path:   str,
    gps_csv_path: str,
    predictor,           # YOLOv11Predictor or MaskRCNNPredictor
    config:       dict,
    output_path:  str,
) -> dict:
    """
    Full end-to-end pipeline: video + GPS → GeoJSON.
    
    Returns the GeoJSON FeatureCollection dict.
    """
    gps_df   = parse_gps_log(gps_csv_path)
    cap      = cv2.VideoCapture(video_path)
    fps_orig = cap.get(cv2.CAP_PROP_FPS)
    target_fps = config["preprocessing"]["frame_sample_fps"]
    sample_every = max(1, round(fps_orig / target_fps))
    
    all_records = []
    frame_idx   = 0
    
    with tqdm(desc="Processing frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % sample_every != 0:
                frame_idx += 1
                continue
            
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            
            # Quality filter
            if is_blurry(frame):
                frame_idx += 1
                pbar.update(1)
                continue
            
            # Preprocess
            processed = letterbox_resize(frame, config["preprocessing"]["input_size"])
            
            # Inference
            detections = predictor.predict_frame(processed)
            
            # GPS geotagging
            lat, lon = interpolate_gps(gps_df, timestamp_ms)
            
            for det in detections:
                record = {
                    "id":          str(uuid.uuid4()),
                    "frame_id":    frame_idx,
                    "timestamp_ms": timestamp_ms,
                    "lat":         lat,
                    "lon":         lon,
                    "class_id":    det.class_id,
                    "class_name":  det.class_name,
                    "confidence":  det.confidence,
                    "mask_area":   det.mask_area,
                    "severity":    det.severity,
                    "bbox":        list(det.bbox),
                }
                all_records.append(record)
            
            frame_idx += 1
            pbar.update(1)
    
    cap.release()
    
    # Spatial deduplication
    clustered = cluster_detections(all_records, config["geotagging"]["cluster_radius_m"])
    
    # Build GeoJSON
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [r["lon"], r["lat"]]   # GeoJSON: [lon, lat]
                },
                "properties": {k: v for k, v in r.items() if k not in ("lat", "lon")}
            }
            for r in clustered
        ]
    }
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)
    
    print(f"[✓] Pipeline complete: {len(clustered)} unique damage locations → {output_path}")
    return geojson
```

**CLI usage**:
```bash
python -m src.pipeline.video_pipeline \
  --video   data/dashcam/videos/drive_001.mp4 \
  --gps     data/dashcam/gps_logs/drive_001.csv \
  --weights runs/yolov11/road_damage_seg/weights/best.pt \
  --model   yolov11 \
  --output  outputs/detections/drive_001.geojson
```

---

## 11. Data Contracts & Schemas

### `DetectionResult` (internal dataclass)

```python
from dataclasses import dataclass
import numpy as np

@dataclass
class DetectionResult:
    bbox:       tuple[float, float, float, float]  # (x1, y1, x2, y2) pixels
    class_id:   int
    class_name: str
    confidence: float           # 0.0 – 1.0
    mask_area:  int             # pixel count of binary mask
    mask:       np.ndarray      # (H, W) uint8 binary mask, same size as input frame
    severity:   dict            # {"score": float, "label": str, "colour": str}
```

### GPS record

```python
# One row in the GPS CSV:
{
    "timestamp_ms": float,     # ms from video start
    "latitude":     float,     # WGS84
    "longitude":    float,     # WGS84
    "altitude_m":   float,     # optional
    "speed_kmh":    float,     # optional
}
```

### GeoJSON Feature (output)

All properties listed in Section 9.1 above. `severity.colour` is a hex string for map rendering.

---

## 12. Configuration Reference

All parameters are in `config.yaml` (Section 2.4). Never hardcode a threshold or path in source — always read from config. Load config once at startup:

```python
import yaml

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
```

Pass `config` dict down to all functions that need parameters. Do not use global variables.

---

## 13. Key Constants & Parameters

| Parameter | Value | Location |
|---|---|---|
| Input image size | 640×640 px | `config.preprocessing.input_size` |
| Frame extraction rate | 5 FPS | `config.preprocessing.frame_sample_fps` |
| Blur threshold (Laplacian var) | 100 | `config.preprocessing.laplacian_threshold` |
| ImageNet mean | [0.485, 0.456, 0.406] | `config.preprocessing.imagenet_mean` |
| ImageNet std | [0.229, 0.224, 0.225] | `config.preprocessing.imagenet_std` |
| NMS IoU threshold | 0.5 | `config.yolov11.iou_threshold` |
| Confidence threshold (YOLO) | 0.25 | `config.yolov11.conf_threshold` |
| YOLOv11 model variant | yolo11m-seg | `config.yolov11.model_variant` |
| YOLOv11 epochs | 50 | `config.yolov11.epochs` |
| YOLOv11 batch size | 16 | `config.yolov11.batch_size` |
| Mask R-CNN backbone | resnet50 | `config.maskrcnn.backbone` |
| Mask R-CNN phase-1 iterations | 5,000 (backbone frozen) | `config.maskrcnn.phase1_iterations` |
| Mask R-CNN phase-2 iterations | 20,000 (all layers unfrozen) | `config.maskrcnn.phase2_iterations` |
| GPS cluster radius | 10 m | `config.geotagging.cluster_radius_m` |
| Severity LOW threshold | 0.33 | `config.geotagging.severity_low_threshold` |
| Severity HIGH threshold | 0.66 | `config.geotagging.severity_high_threshold` |
| Train / Val / Test split | 70 / 15 / 15 % | `config.dataset.{train,val,test}_ratio` |
| Random seed | 42 | `config.dataset.random_seed` |
| Number of classes | 10 | length of `config.classes` |
| Otsu fallback block size | 51 | `config.traditional_cv.otsu_fallback_block_size` |
| Min crack aspect ratio | 3.0 | `config.traditional_cv.min_crack_aspect_ratio` |
| Min pothole area (px) | 2000 | `config.traditional_cv.min_pothole_area` |

---

## 14. Testing Strategy

### Unit Tests

Each test file covers one module. Run with:
```bash
pytest tests/ -v --tb=short
```

| Test file | What to test |
|---|---|
| `test_preprocessor.py` | `is_blurry()` returns True for synthetic blurry image; `letterbox_resize()` output shape is always 640×640; `normalise()` output mean ≈ 0 |
| `test_gps_interpolator.py` | Interpolation between two known GPS points returns expected midpoint lat/lon; clamping at log boundaries |
| `test_severity.py` | Zero mask area → score = 0; large mask + high conf → HIGH label; boundaries at 0.33 and 0.66 |
| `test_clusterer.py` | Two records 5 m apart → merged to 1; two records 15 m apart → kept as 2; highest severity kept |
| `test_merger.py` | Duplicate images (same phash) removed; class IDs normalised correctly; output is valid COCO JSON |
| `test_splitter.py` | No image_id in more than one split; class distribution within ±5% across splits |
| `test_traditional_cv.py` | Synthetic dark stripe on grey frame → at least one crack detection; blank frame → zero detections |
| `test_api.py` | `GET /health` returns 200; `POST /upload/video` with valid MP4 returns job_id; `GET /detections/{bad_id}` returns 404 |

### Integration Test

```bash
# End-to-end smoke test: 30-second dashcam clip + synthetic GPS log
python scripts/smoke_test.py \
  --video  tests/fixtures/sample_30s.mp4 \
  --gps    tests/fixtures/sample_30s.csv \
  --output /tmp/smoke_test_output.geojson
# Assert: output file exists, is valid GeoJSON, has >= 1 feature
```

---

## Implementation Order

Follow this sequence to avoid dependency blockers:

```
Phase 1 (Data)       →  downloader → merger → splitter → preprocessor → augmentor
Phase 2 (Baseline)   →  traditional_cv → metrics (baseline evaluation)
Phase 3 (YOLOv11)    →  coco_to_yolo → yolov11/trainer → yolov11/predictor → metrics
Phase 4 (Mask R-CNN) →  maskrcnn/trainer → maskrcnn/predictor → metrics
Phase 5 (Geo)        →  gps_parser → interpolator → severity → clusterer
Phase 6 (Eval)       →  comparator → select final model
Phase 7 (Dashboard)  →  FastAPI schemas → routers → React MapView → DamageTable
Phase 8 (Pipeline)   →  video_pipeline (ties all phases together) → batch_pipeline
```

> **Claude Code instruction**: When implementing any module, first read this file in full, then implement exactly the functions, class names, file paths, and config key names specified here. Do not rename modules or change the directory structure. If a function signature here conflicts with library requirements, preserve the function name and adapt the internals.
