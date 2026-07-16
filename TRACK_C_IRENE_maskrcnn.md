# Track C — Irene Goh: Mask R-CNN R50-FPN (Train + Predict)

> **Depends on**: Day 0 contract only. Mirrors Track B's independence pattern —
> you and Lui both build against the stub in parallel and never touch each other's
> files, even though you're solving structurally the same problem (train + predict).
> **Never blocked on Track A, B, or D.**

---

## C1 — Config Builder + Stub Dataset Registration

**File**: `src/models/maskrcnn/trainer.py` (config portion)

```python
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data.datasets import register_coco_instances
import os

def register_datasets(splits_dir: str, prefix: str = "road_damage"):
    """Call once with data/stub for plumbing, again with data/splits at CP1."""
    register_coco_instances(
        f"{prefix}_train", {},
        f"{splits_dir}/train/annotations.json", f"{splits_dir}/train/images",
    )
    register_coco_instances(
        f"{prefix}_val", {},
        f"{splits_dir}/val/annotations.json", f"{splits_dir}/val/images",
    )

def setup_cfg(config: dict, phase: int = 1, dataset_prefix: str = "road_damage") -> "CfgNode":
    """
    phase=1: backbone frozen (RPN + heads adapt)
    phase=2: all layers unfrozen (joint fine-tuning)
    """
    mc = config["maskrcnn"]
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        if mc["backbone"] == "resnet50" else
        "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"
    ))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    cfg.DATASETS.TRAIN = (f"{dataset_prefix}_train",)
    cfg.DATASETS.TEST  = (f"{dataset_prefix}_val",)
    cfg.DATALOADER.NUM_WORKERS = mc["workers"]
    cfg.SOLVER.IMS_PER_BATCH   = mc["batch_size"]
    cfg.SOLVER.BASE_LR         = mc[f"phase{phase}_lr"]
    cfg.SOLVER.MAX_ITER        = mc[f"phase{phase}_epochs"] * 1000  # ≈ 5,000 / 20,000
    cfg.SOLVER.MOMENTUM        = mc["momentum"]
    cfg.SOLVER.WEIGHT_DECAY    = mc["weight_decay"]
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = mc["roi_heads_batch"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 10
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = mc["score_threshold"]
    cfg.TEST.DETECTIONS_PER_IMAGE = 100
    cfg.OUTPUT_DIR = f"runs/maskrcnn/phase{phase}"
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    cfg.MODEL.BACKBONE.FREEZE_AT = 4 if phase == 1 else 0
    return cfg
```

**Stub test:** call `register_datasets("data/stub")` — but note the stub COCO JSON is a single `instances.json`, not split into train/val. For C1's plumbing purposes, copy `data/stub/instances.json` to act as both a fake "train" and "val" registration target (or symlink), just to prove Detectron2 loads the format correctly. This is throwaway scaffolding, not the real train/val logic.

---

## C2 — Two-Phase Training (stub plumbing, then real at CP1)

**File**: `src/models/maskrcnn/trainer.py` (training portion)

```python
from detectron2.engine import DefaultTrainer

def train(config: dict, dataset_prefix: str = "road_damage"):
    # Phase 1: backbone frozen
    cfg1 = setup_cfg(config, phase=1, dataset_prefix=dataset_prefix)
    trainer1 = DefaultTrainer(cfg1)
    trainer1.resume_or_load(resume=False)
    trainer1.train()

    # Phase 2: load phase-1 weights, unfreeze everything
    cfg2 = setup_cfg(config, phase=2, dataset_prefix=dataset_prefix)
    cfg2.MODEL.WEIGHTS = os.path.join(cfg1.OUTPUT_DIR, "model_final.pth")
    trainer2 = DefaultTrainer(cfg2)
    trainer2.resume_or_load(resume=False)
    trainer2.train()
```

**Step C2a — stub plumbing run:** reduce `phase1_epochs`/`phase2_epochs` in a local override (e.g. to a few dozen iterations, not 5,000/20,000) just to confirm both phases execute, checkpoint, and phase 2 successfully loads phase 1's weights. Accuracy is irrelevant here — you're proving the two-phase mechanics work.

**Step C4 — real run (triggered at CP1):** once Track A's real split is ready, call `register_datasets("data/splits")` and run `train()` with the full config values (5,000 / 20,000 iterations). This is a long background job — same pattern as Track B's B4, don't block on it synchronously.

**Training output:** `runs/maskrcnn/phase2/model_final.pth`

---

## C3 — Predictor (must match the Day-0 `DetectionResult` contract exactly — same shape as Track B's)

**File**: `src/models/maskrcnn/predictor.py`

```python
from detectron2.engine import DefaultPredictor
import numpy as np
from src.pipeline.schemas import DetectionResult

class MaskRCNNPredictor:
    def __init__(self, weights_path: str, cfg, class_names: list):
        cfg.MODEL.WEIGHTS = weights_path
        self.predictor = DefaultPredictor(cfg)
        self.class_names = class_names

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        outputs = self.predictor(frame_bgr)
        instances = outputs["instances"].to("cpu")

        if len(instances) == 0:
            return []

        boxes   = instances.pred_boxes.tensor.numpy()
        scores  = instances.scores.numpy()
        classes = instances.pred_classes.numpy()
        masks   = instances.pred_masks.numpy()

        detections = []
        for i in range(len(instances)):
            mask_binary = masks[i].astype(np.uint8)
            mask_area = int(mask_binary.sum())
            x1, y1, x2, y2 = boxes[i]
            detections.append(DetectionResult(
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                class_id=int(classes[i]),
                class_name=self.class_names[int(classes[i])],
                confidence=float(scores[i]),
                mask_area=mask_area,
                mask=mask_binary,
                severity={},   # same contract discipline as Track B — filled downstream by Track D
            ))
        return detections
```

**Critical cross-check with Lui (Track B):** the two of you never edit each other's files, but you should each independently verify your predictor's output list is structurally interchangeable — i.e. `src/evaluation/comparator.py` (Track D) should be able to call either predictor's `predict_frame()` and get back the exact same shape. A 5-minute message exchange confirming this (not a code review, not a blocking dependency) avoids surprises at CP4.

---

## C5 — Post-training validation

Once C4's real weights exist:
1. Run `predictor.predict_frame()` on real test-split images.
2. Visually spot-check masks on irregular-shaped damage — alligator cracking (D20), potholes (D40) — where two-stage segmentation is expected to outperform YOLO's prototype-mask approach per the report's discussion (§II-F-4).
3. Hand results to **Track D at CP3**.

---

## What to do while C4 trains in the background

Phase 2 alone is 20,000 iterations — will run for hours:
- Pick up **Phase 9 float work** (privacy/docs)
- Help stress-test Track D's evaluation harness with fabricated Mask-R-CNN-shaped predictions if useful
- Prepare the C5 visual spot-check script in advance

---

## Track C summary checklist

- [ ] C1: stub dataset registers successfully in Detectron2, `setup_cfg()` builds both phase configs without error
- [ ] C2a: stub plumbing run — both phases execute, phase 2 loads phase 1 weights correctly
- [ ] C3: predictor returns `list[DetectionResult]` with `severity={}`, structurally identical to Track B's output
- [ ] **CP1 trigger received** → register real datasets, launch C4 real training in background
- [ ] C4: `runs/maskrcnn/phase2/model_final.pth` exists
- [ ] C5: visual spot-check done, hand off to Track D at **CP3**
