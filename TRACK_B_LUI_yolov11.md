# Track B — Lui Qiu Yang: YOLOv11-seg (Train + Predict)

> **Depends on**: Day 0 contract only (`DetectionResult` shape + `data/stub/`).
> **Never blocked on Track A, C, or D.** B1–B3 run entirely against the stub dataset.
> B4 (real training) kicks off the moment Track A hits CP1, as a background job —
> you don't sit and wait for it, you move to float work or B5 tooling while it runs.

---

## Current implementation status

Updated after B4 attempt 1 diagnosis on HPC (2026-07-19):

- B1 stub conversion is implemented and tested in `src/data/coco_to_yolo.py`.
- B1 real CP1 conversion is implemented through `prepare_yolo_split_dataset()`.
  It converts Track A's `data/splits/{train,val,test}/annotations.json` files
  into YOLO `labels/` folders and writes `data/splits/dataset.yaml`.
- B2/B4 training is wired through `src/models/yolov11/training_cli.py`.
  Use `--prepare-only` to verify real labels before launching the long GPU run.
  Stub runs use `runs/yolov11/road_damage_seg_stub`; the real B4 run alone
  uses `runs/yolov11/road_damage_seg`, preventing an earlier plumbing run from
  sending B4 output to an unexpected auto-suffixed directory.
- B3 predictor is implemented in `src/models/yolov11/predictor.py` and returns
  `DetectionResult` objects with `severity={}` for Track D.
- B4/B5 verification gates now exist:
  `scripts/check_yolo_dataset.py`, `scripts/check_yolov11_run.py`,
  `scripts/track_b_status.py`, and `src/models/yolov11/spot_check.py`.
- CP1 and B1 are ready on HPC. Real conversion produced train 9,347 images /
  11,280 instances, val 2,003 / 2,394, and test 2,003 / 2,421. Every image has
  a corresponding YOLO label file and `check_yolo_dataset.py` passes.
- The 10-class schema is retained, but `D0w0` has no training instances and
  only one validation instance. B4 cannot learn that class, so report its
  result as a dataset limitation rather than a model failure.
- B4 attempt 1 is rejected. It used explicit AdamW with `lr0=0.01`; segment
  loss became non-finite at epoch 12, all losses became non-finite by epoch 15,
  and patience stopped the diverged run at epoch 20. Its preserved epoch-10
  `best.pt` reached mask mAP50 0.0496 and mask mAP50-95 0.0158, but it is not
  accepted as the Track B handoff model.
- The corrected B4 configuration uses AdamW with `lr0=0.001`, matching
  Ultralytics' Adam-family guidance for unstable fine-tuning. Dataset checks
  now reject non-finite and zero-area polygons, and run checks reject any
  non-finite loss while reporting the best finite epoch.
- B4 and B5 remain pending until the corrected real run and visual spot-check
  both pass.

Recommended one-step-at-a-time command order after Track A dataset build on HPC:

```bash
python scripts/track_b_status.py
bash scripts/run_training_yolo.sh --mode real --prepare-only
python scripts/check_yolo_dataset.py --dataset-yaml data/splits/dataset.yaml
bash scripts/run_training_yolo.sh --mode real --device 0
python scripts/check_yolov11_run.py --run-dir runs/yolov11/road_damage_seg
python -m src.models.yolov11.spot_check --max-images 10
```

Expected final Track B handoff evidence:

- `data/splits/dataset.yaml`
- `data/splits/{train,val,test}/labels/*.txt`
- `runs/yolov11/road_damage_seg/weights/best.pt`
- `runs/yolov11/road_damage_seg/args.yaml`
- `runs/yolov11/road_damage_seg/results.csv`
- `outputs/yolov11_spot_check/summary.json`
- `outputs/yolov11_spot_check/*_spot_check.jpg`

---

## B1 — COCO → YOLO-seg Conversion + dataset.yaml

Build and test this against **`data/stub/instances.json`** first.

**File**: `src/data/coco_to_yolo.py`

The block below is the original implementation guidance. The source file and
its tests are canonical; the implemented version also validates polygons,
clears stale labels, prepares all three real splits, and writes `dataset.yaml`.

```python
"""
Converts COCO JSON polygon annotations into YOLO segmentation .txt format,
and generates the dataset.yaml Ultralytics needs.

YOLO segmentation label format (one .txt per image):
  <class_id> <x1_norm> <y1_norm> <x2_norm> <y2_norm> ...
  coordinates normalised to [0, 1] by image width/height, one line per instance
"""
import json
import yaml
from pathlib import Path

def coco_to_yolo_seg(coco_json_path: str, labels_out_dir: str):
    with open(coco_json_path) as f:
        coco = json.load(f)

    images_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    Path(labels_out_dir).mkdir(parents=True, exist_ok=True)

    for img_id, img in images_by_id.items():
        w, h = img["width"], img["height"]
        lines = []
        for ann in anns_by_image.get(img_id, []):
            cls_id = ann["category_id"]
            for polygon in ann["segmentation"]:
                norm_coords = []
                for i in range(0, len(polygon), 2):
                    norm_coords.extend([f"{polygon[i] / w:.6f}", f"{polygon[i+1] / h:.6f}"])
                lines.append(f"{cls_id} " + " ".join(norm_coords))

        label_filename = Path(img["file_name"]).stem + ".txt"
        with open(Path(labels_out_dir) / label_filename, "w") as f:
            f.write("\n".join(lines))

    print(f"[✓] Converted {len(images_by_id)} images to YOLO-seg label format")

def generate_dataset_yaml(splits_dir: str, class_names: list, output_path: str):
    yaml_content = {
        "path": str(Path(splits_dir).resolve()),
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    with open(output_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    print(f"[✓] Wrote dataset.yaml → {output_path}")
```

**Stub test:** point `coco_to_yolo_seg` at `data/stub/instances.json`, confirm 20 `.txt` label files are produced with correctly normalised coordinates (spot-check one by hand).

---

## B2 — Training (stub plumbing run, then real run at CP1)

**File**: `src/models/yolov11/trainer.py`

The block below is the original implementation guidance. The source file is
canonical and additionally supports the 3-epoch stub override, explicit device
selection, and configured worker count.

```python
from ultralytics import YOLO

def train(config: dict, dataset_yaml_path: str = "data/splits/dataset.yaml"):
    yolo_cfg = config["yolov11"]
    model = YOLO(f"{yolo_cfg['model_variant']}.pt")   # downloads COCO pretrained weights

    results = model.train(
        data   = dataset_yaml_path,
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

**Step B2a — stub plumbing run:** point `dataset_yaml_path` at a `dataset.yaml` generated from the stub (via B1). Run 2–3 epochs only — this **will not converge on 20 images**, that's expected and fine. The goal is proving the training loop starts, logs, and checkpoints without crashing, before real data exists.

**Step B4 — real run (triggered at CP1):** once Track A publishes `config.yaml → paths.data_splits`, regenerate `dataset.yaml` against the real split and run the full 50-epoch config. This is a long background job — kick it off and move to B5/float work rather than waiting on it synchronously.

**Training output:** `runs/yolov11/road_damage_seg/weights/best.pt`

---

## B3 — Predictor (must match the Day-0 `DetectionResult` contract exactly)

**File**: `src/models/yolov11/predictor.py`

The block below is the original implementation guidance. The source file and
predictor tests are canonical.

```python
from ultralytics import YOLO
import numpy as np
from src.pipeline.schemas import DetectionResult

class YOLOv11Predictor:
    def __init__(self, weights_path: str, config: dict):
        self.model = YOLO(weights_path)
        self.conf  = config["yolov11"]["conf_threshold"]
        self.iou   = config["yolov11"]["iou_threshold"]
        self.class_names = list(config["classes"].values())

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        results = self.model.predict(
            source=frame_bgr, conf=self.conf, iou=self.iou, task="segment", verbose=False,
        )[0]

        detections = []
        if results.masks is None:
            return detections

        for box, mask, cls_id, conf in zip(
            results.boxes.xyxy.cpu().numpy(),
            results.masks.data.cpu().numpy(),
            results.boxes.cls.cpu().numpy().astype(int),
            results.boxes.conf.cpu().numpy(),
        ):
            x1, y1, x2, y2 = box
            mask_binary = (mask > 0.5).astype(np.uint8)
            mask_area = int(mask_binary.sum())
            detections.append(DetectionResult(
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                class_id=int(cls_id),
                class_name=self.class_names[cls_id] if cls_id < len(self.class_names) else "unknown",
                confidence=float(conf),
                mask_area=mask_area,
                mask=mask_binary,
                severity={},   # left empty — Track D's severity.py fills this downstream
            ))
        return detections
```

**Note the contract discipline:** `severity={}` is intentional — this predictor's only job is detection, not scoring. Track D's harness and pipeline fill severity in afterward. This is exactly what lets Track D build against a fabricated `DetectionResult` today and swap in this real predictor later without changing anything downstream.

---

## B5 — Post-training validation

Once B4's real weights exist:
1. Run `python -m src.models.yolov11.spot_check --max-images 10` on real
   test-split images.
2. Visually confirm masks look reasonable, especially on thin longitudinal cracks (the report specifically flags letterboxing as protecting these from distortion — check masks aren't stretched/broken).
3. Confirm `outputs/yolov11_spot_check/summary.json` and preview JPGs exist.
4. Hand results to **Track D at CP2** for the evaluation harness.

---

## What to do while B4 trains in the background

Training up to 50 epochs on 9,347 images will take hours. Don't idle:
- Pick up **Phase 9 float work** (privacy/docs) from the integration document
- Write/expand `test_gps_interpolator.py`-style unit tests if Track D needs a second pair of hands
- Pre-build the visual spot-check script for B5 so it's ready the moment weights land

---

## Track B summary checklist

- [x] B1: stub COCO → YOLO-seg conversion implemented and covered by tests
- [x] B1 real CP1 path: Track A COCO splits convert into YOLO labels + `dataset.yaml`
- [x] B2a: stub plumbing path implemented; local run evidence is only 3 epochs, accuracy irrelevant
- [x] B3: predictor returns `list[DetectionResult]` with `severity={}`, matches Day-0 schema exactly
- [x] **CP1 trigger received on HPC**: 9,347 / 2,003 / 2,003 image splits; `--prepare-only` and `check_yolo_dataset.py` passed
- [x] B4 attempt 1 diagnosed and rejected: segment loss `NaN` from epoch 12; early stop at epoch 20 was not normal convergence
- [ ] B4: `runs/yolov11/road_damage_seg/weights/best.pt` exists
- [ ] B4 verification: `check_yolov11_run.py` reports finite losses and best-epoch metrics; if status is `review_early_stop`, confirm the Ultralytics log records normal finite convergence
- [ ] B5: visual spot-check done, summary/previews saved, hand off to Track D at **CP2**
