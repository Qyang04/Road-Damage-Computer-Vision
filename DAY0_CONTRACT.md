# Day 0 — Contract & Stub Environment

> **Owner**: All 4, together, ~2 hours, before any track work begins.
> **Goal**: Freeze every shape that tracks will build against, so nobody's Day-1
> work depends on anyone else's code existing yet.
> **Deliverable**: `config.yaml`, `DetectionResult` dataclass, `data/stub/` (20 images
> + COCO JSON), `data/stub_gps/` (synthetic GPS CSV), a sample GeoJSON file.

---

## 1. Repo skeleton (SJL sets this up, everyone reviews)

```
road-damage-detection/
├── config.yaml
├── requirements.txt
├── data/
│   ├── raw/                # Track A fills this
│   ├── merged/
│   ├── splits/
│   ├── stub/                # THIS phase — 20 dummy images + COCO JSON
│   └── stub_gps/            # THIS phase — synthetic GPS CSV
├── src/
│   ├── data/                # Track A
│   ├── models/
│   │   ├── baseline/        # Track A
│   │   ├── yolov11/         # Track B
│   │   └── maskrcnn/        # Track C
│   ├── geotagging/          # Track D
│   ├── evaluation/          # Track D
│   ├── pipeline/            # Integration (CP5)
│   └── api/                 # Track D
├── dashboard/                # Track D
├── tests/
└── outputs/
```

---

## 2. `config.yaml` (SJL owns writing it; full skeleton, even for unimplemented parts)

```yaml
paths:
  data_raw:       data/raw
  data_merged:    data/merged
  data_splits:    data/splits
  data_stub:      data/stub          # used by all tracks until CP1
  dashcam_videos: data/dashcam/videos
  gps_logs:       data/dashcam/gps_logs
  runs:           runs
  outputs:        outputs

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

classes:
  0: D00   # Longitudinal crack
  1: D01   # Longitudinal construction joint
  2: D0w0  # Longitudinal crack (wide)
  3: D10   # Transverse crack
  4: D11   # Transverse construction joint
  5: D20   # Alligator crack
  6: D40   # Pothole
  7: D43   # Cross-walk blur
  8: D44   # White line blur
  9: D50   # Manhole cover / utility access

preprocessing:
  input_size:       640
  frame_sample_fps: 5
  laplacian_threshold: 100
  imagenet_mean:    [0.485, 0.456, 0.406]
  imagenet_std:     [0.229, 0.224, 0.225]

augmentation:
  horizontal_flip_prob: 0.5
  rotation_limit:       15
  brightness_limit:     0.3
  contrast_limit:       0.3
  mosaic_prob:          0.5
  random_crop_scale:    [0.5, 1.0]

yolov11:
  model_variant:  yolo11m-seg
  pretrained:     true
  epochs:         50
  batch_size:     16
  imgsz:          640
  lr0:            0.001
  lrf:            0.01
  optimizer:      AdamW
  cos_lr:         true
  warmup_epochs:  3
  patience:       10
  iou_threshold:  0.5
  conf_threshold: 0.25
  workers:        8
  device:         0

maskrcnn:
  backbone:       resnet50
  pretrained:     true
  phase1_epochs:  5      # ≈ 5,000 iterations
  phase1_lr:      0.001
  phase2_epochs:  20     # ≈ 20,000 iterations
  phase2_lr:      0.001
  momentum:       0.9
  weight_decay:   0.0001
  batch_size:     4
  roi_heads_batch: 512
  nms_threshold:  0.5
  score_threshold: 0.05
  workers:        4
  device:         0

geotagging:
  cluster_radius_m: 10
  severity_low_threshold:  0.33
  severity_high_threshold: 0.66

evaluation:
  mask_iou_match_threshold: 0.50   # matching protocol threshold, Track D
  model_selection_delta_ap50: 0.05
  model_selection_min_fps: 30

traditional_cv:
  gaussian_kernel: 5
  otsu_fallback_block_size: 51
  canny_low_ratio:  0.33
  canny_high_ratio: 0.66
  morph_kernel:     3
  min_crack_aspect_ratio: 3.0
  max_crack_area:   5000
  min_pothole_area: 2000
  max_pothole_aspect_ratio: 2.0

api:
  host: 0.0.0.0
  port: 8000
  max_upload_size_mb: 500

dashboard:
  api_base_url: http://localhost:8000
  default_map_center: [3.1390, 101.6869]
  default_zoom: 13
```

**Sync point marker**: `paths.data_splits` starts pointing nowhere useful. At **CP1**, Track A updates this key once real data is ready — every other track reads this key, not a hardcoded path, so the swap is one line.

---

## 3. `DetectionResult` — the shape every predictor and every downstream consumer must use (Lui owns writing it)

**File**: `src/pipeline/schemas.py`

```python
from dataclasses import dataclass
import numpy as np

@dataclass
class DetectionResult:
    bbox:       tuple[float, float, float, float]  # (x1, y1, x2, y2) pixels
    class_id:   int                      # 0–9, matches config.yaml → classes
    class_name: str                      # e.g. "D40"
    confidence: float                    # 0.0 – 1.0
    mask_area:  int                      # pixel count of binary mask
    mask:       np.ndarray               # (H, W) uint8 binary mask, same size as input frame
    severity:   dict                     # {"score": float, "label": str, "colour": str} — filled by Track D, empty dict until then
```

**Contract rules everyone follows:**
- Track B's YOLO predictor and Track C's Mask R-CNN predictor **must both return `list[DetectionResult]`** from a `predict_frame(frame_bgr: np.ndarray)` method — this is what lets Track D build an evaluation harness against fabricated instances of this class without needing either model to exist yet.
- `severity` is left as `{}` by the model predictors — Track D's `severity.py` fills it in later, never the predictor itself.

---

## 4. Stub dataset generator (Irene owns writing + running it)

**File**: `scripts/generate_stub_dataset.py`

```python
"""
Generates a tiny stub dataset: 20 synthetic images with hand-made COCO
polygon annotations covering all 10 damage classes at least once.
Every track builds and unit-tests against this before real data or real
trained weights exist. Not meant to train a usable model — only to prove
each pipeline stage runs end-to-end.
"""
import json
import numpy as np
import cv2
from pathlib import Path

CLASSES = ["D00", "D01", "D0w0", "D10", "D11", "D20", "D40", "D43", "D44", "D50"]

def generate_stub_dataset(output_dir: str, n_images: int = 20, seed: int = 42):
    rng = np.random.default_rng(seed)
    images_dir = Path(output_dir) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    images, annotations = [], []
    ann_id = 0

    for img_id in range(n_images):
        h, w = 640, 640
        frame = (np.full((h, w, 3), 120, dtype=np.uint8)
                 + rng.integers(-10, 10, (h, w, 3)).astype(np.uint8))
        filename = f"stub_{img_id:03d}.jpg"
        cv2.imwrite(str(images_dir / filename), frame)
        images.append({"id": img_id, "file_name": filename, "width": w, "height": h})

        # Ensure every one of the 10 classes appears at least once across the stub
        forced_class = img_id % len(CLASSES)
        n_instances = rng.integers(1, 3)
        classes_this_image = [forced_class] + [int(rng.integers(0, 10)) for _ in range(n_instances - 1)]

        for cls_id in classes_this_image:
            cx, cy = rng.integers(100, w - 100), rng.integers(100, h - 100)
            size = rng.integers(20, 60)
            angles = np.linspace(0, 2 * np.pi, 8)
            poly = []
            for a in angles:
                r = size + rng.integers(-10, 10)
                poly.extend([float(cx + r * np.cos(a)), float(cy + r * np.sin(a))])
            xs, ys = poly[0::2], poly[1::2]
            bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
            area = bbox[2] * bbox[3]

            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": cls_id,
                "segmentation": [poly], "bbox": bbox, "area": area, "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "info": {"description": "Stub dataset for parallel-track development"},
        "categories": [{"id": i, "name": c, "supercategory": "damage"} for i, c in enumerate(CLASSES)],
        "images": images,
        "annotations": annotations,
    }
    with open(Path(output_dir) / "instances.json", "w") as f:
        json.dump(coco, f, indent=2)
    print(f"[✓] Stub dataset: {n_images} images, {len(annotations)} annotations → {output_dir}")

if __name__ == "__main__":
    generate_stub_dataset("data/stub")
```

Run once: `python scripts/generate_stub_dataset.py`. Commit `data/stub/` to the repo (it's tiny) so everyone has an identical copy from minute one.

---

## 5. GeoJSON schema + synthetic GPS fixture (Ong owns writing it)

**Sample GeoJSON** (`data/stub/sample_output.geojson` — hand-written, defines the contract Track D's API/dashboard build against):

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": { "type": "Point", "coordinates": [101.6869, 3.1390] },
      "properties": {
        "id": "det_001",
        "frame_id": 42,
        "timestamp_ms": 8400,
        "class_id": 6,
        "class_name": "D40",
        "confidence": 0.87,
        "mask_area": 3452,
        "severity": { "score": 0.71, "label": "HIGH", "colour": "#e74c3c" },
        "bbox": [120.5, 88.2, 340.1, 210.4]
      }
    }
  ]
}
```

**Synthetic GPS log generator**

**File**: `scripts/generate_stub_gps.py`

```python
"""
Generates a synthetic GPS CSV log for smoke-testing the geotagging pipeline.
Per report §III-C-3 this is a software integration fixture only — never
represents a claim about validated real-world GPS accuracy.
"""
import csv
from pathlib import Path

def generate_synthetic_gps_log(output_csv: str, duration_s: int = 30, hz: float = 2.0,
                                 start_lat: float = 3.1390, start_lon: float = 101.6869):
    n_points = int(duration_s * hz)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_ms", "latitude", "longitude", "altitude_m", "speed_kmh"])
        for i in range(n_points):
            t_ms = int(i * (1000 / hz))
            lat = start_lat + i * 0.00001
            lon = start_lon + i * 0.000012
            writer.writerow([t_ms, round(lat, 6), round(lon, 6), 42.0, 15.0])
    print(f"[✓] Synthetic GPS log ({n_points} points) → {output_csv}")

if __name__ == "__main__":
    generate_synthetic_gps_log("data/stub_gps/drive_stub.csv")
```

---

## 6. Day 0 exit checklist (all 4 sign off before splitting into tracks)

- [ ] `config.yaml` committed, all 4 have read it
- [ ] `src/pipeline/schemas.py` with `DetectionResult` committed
- [ ] `data/stub/images/` has 20 images, `data/stub/instances.json` validates as COCO JSON, all 10 classes represented
- [ ] `data/stub_gps/drive_stub.csv` exists and has the 5 required columns
- [ ] `data/stub/sample_output.geojson` committed
- [ ] Everyone confirms: "I will build and test against the stub/fixtures above, and only touch `config.yaml` paths at the integration checkpoints — not shared pipeline code."

Once this checklist is green, split into the 4 tracks — see the separate track documents.
