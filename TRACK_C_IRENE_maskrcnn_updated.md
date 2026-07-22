# Track C — Irene Goh: Mask R-CNN R50-FPN (Train + Predict)

Depends on: Day 0 contract only. Mirrors Track B's independence pattern — you and
Lui both build against the stub in parallel and never touch each other's files, even
though you're solving structurally the same problem (train + predict). Never blocked
on Track A, B, or D.

---

## C1 — Config Builder + Stub Dataset Registration

**File:** `src/models/maskrcnn/trainer.py` (config portion)

```python
import os
import copy
from mmengine.config import Config
from mmdet.utils import register_all_modules

register_all_modules()

CLASSES = ("D00", "D01", "D0w0", "D10", "D11", "D20", "D40", "D43", "D44", "D50")

def build_cfg(config: dict, phase: int = 1,
              train_ann: str = "data/stub/train/annotations.json",
              train_img: str = "data/stub/train/images",
              val_ann: str   = "data/stub/val/annotations.json",
              val_img: str   = "data/stub/val/images") -> Config:
    """
    phase=1: backbone frozen (RPN + heads adapt, 5 000 iters)
    phase=2: all layers unfrozen (joint fine-tuning, 20 000 iters)
    All numeric values are locked per Stage 1 report TABLE XV — do not change.
    """
    mc = config["maskrcnn"]
    max_iter = mc[f"phase{phase}_epochs"] * 1000  # 5 000 / 20 000

    cfg_dict = dict(
        # ── model ──────────────────────────────────────────────────────────
        model=dict(
            type="MaskRCNN",
            data_preprocessor=dict(
                type="DetDataPreprocessor",
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                bgr_to_rgb=True,
                pad_mask=True,
                pad_size_divisor=32,
            ),
            backbone=dict(
                type="ResNet",
                depth=50,
                num_stages=4,
                out_indices=(0, 1, 2, 3),
                frozen_stages=4 if phase == 1 else -1,  # locked per report
                norm_cfg=dict(type="BN", requires_grad=True),
                norm_eval=True,
                style="pytorch",
                init_cfg=dict(
                    type="Pretrained",
                    checkpoint="torchvision://resnet50",
                ),
            ),
            neck=dict(
                type="FPN",
                in_channels=[256, 512, 1024, 2048],
                out_channels=256,
                num_outs=5,
            ),
            rpn_head=dict(
                type="RPNHead",
                in_channels=256,
                feat_channels=256,
                anchor_generator=dict(
                    type="AnchorGenerator",
                    scales=[8],
                    ratios=[0.5, 1.0, 2.0],
                    strides=[4, 8, 16, 32, 64],
                ),
                bbox_coder=dict(
                    type="DeltaXYWHBBoxCoder",
                    target_means=[0.0, 0.0, 0.0, 0.0],
                    target_stds=[1.0, 1.0, 1.0, 1.0],
                ),
                loss_cls=dict(type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0),
                loss_bbox=dict(type="L1Loss", loss_weight=1.0),
            ),
            roi_head=dict(
                type="StandardRoIHead",
                bbox_roi_extractor=dict(
                    type="SingleRoIExtractor",
                    roi_layer=dict(type="RoIAlign", output_size=7, sampling_ratio=0),
                    out_channels=256,
                    featmap_strides=[4, 8, 16, 32],
                ),
                bbox_head=dict(
                    type="Shared2FCBBoxHead",
                    in_channels=256,
                    fc_out_channels=1024,
                    roi_feat_size=7,
                    num_classes=10,          # locked: 10 damage classes
                    bbox_coder=dict(
                        type="DeltaXYWHBBoxCoder",
                        target_means=[0.0, 0.0, 0.0, 0.0],
                        target_stds=[0.1, 0.1, 0.2, 0.2],
                    ),
                    reg_class_agnostic=False,
                    loss_cls=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
                    loss_bbox=dict(type="L1Loss", loss_weight=1.0),
                ),
                mask_roi_extractor=dict(
                    type="SingleRoIExtractor",
                    roi_layer=dict(type="RoIAlign", output_size=14, sampling_ratio=0),
                    out_channels=256,
                    featmap_strides=[4, 8, 16, 32],
                ),
                mask_head=dict(
                    type="FCNMaskHead",
                    num_convs=4,
                    in_channels=256,
                    conv_out_channels=256,
                    num_classes=10,          # locked: 10 damage classes
                    loss_mask=dict(type="CrossEntropyLoss", use_mask=True, loss_weight=1.0),
                ),
            ),
            train_cfg=dict(
                rpn=dict(
                    assigner=dict(type="MaxIoUAssigner", pos_iou_thr=0.7, neg_iou_thr=0.3,
                                  min_pos_iou=0.3, match_low_quality=True, ignore_iof_thr=-1),
                    sampler=dict(type="RandomSampler", num=256, pos_fraction=0.5,
                                 neg_pos_ub=-1, add_gt_as_proposals=False),
                    allowed_border=-1, pos_weight=-1, debug=False,
                ),
                rpn_proposal=dict(nms_pre=2000, max_per_img=1000,
                                  nms=dict(type="nms", iou_threshold=0.7), min_bbox_size=0),
                rcnn=dict(
                    assigner=dict(type="MaxIoUAssigner", pos_iou_thr=0.5, neg_iou_thr=0.5,
                                  min_pos_iou=0.5, match_low_quality=True, ignore_iof_thr=-1),
                    sampler=dict(type="RandomSampler", num=512,   # locked: 512 RoIs
                                 pos_fraction=0.25, neg_pos_ub=-1, add_gt_as_proposals=True),
                    mask_size=28, pos_weight=-1, debug=False,
                ),
            ),
            test_cfg=dict(
                rpn=dict(nms_pre=1000, max_per_img=1000,
                         nms=dict(type="nms", iou_threshold=0.7), min_bbox_size=0),
                rcnn=dict(
                    score_thr=mc["score_threshold"],      # locked: 0.05
                    nms=dict(type="nms", iou_threshold=mc["nms_threshold"]),  # locked: 0.5
                    max_per_img=100,                      # locked: 100 instances
                    mask_thr_binary=0.5,
                ),
            ),
        ),

        # ── data ───────────────────────────────────────────────────────────
        train_dataloader=dict(
            batch_size=mc["batch_size"],          # locked: 4
            num_workers=mc["workers"],
            dataset=dict(
                type="CocoDataset",
                metainfo=dict(classes=CLASSES),
                ann_file=train_ann,
                data_prefix=dict(img=train_img),
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=[
                    dict(type="LoadImageFromFile"),
                    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
                    dict(type="Resize", scale=(640, 640), keep_ratio=True),
                    dict(type="RandomFlip", prob=0.5),
                    dict(type="PackDetInputs"),
                ],
            ),
            sampler=dict(type="DefaultSampler", shuffle=True),
        ),
        val_dataloader=dict(
            batch_size=1,
            num_workers=mc["workers"],
            dataset=dict(
                type="CocoDataset",
                metainfo=dict(classes=CLASSES),
                ann_file=val_ann,
                data_prefix=dict(img=val_img),
                pipeline=[
                    dict(type="LoadImageFromFile"),
                    dict(type="Resize", scale=(640, 640), keep_ratio=True),
                    dict(type="PackDetInputs"),
                ],
            ),
            sampler=dict(type="DefaultSampler", shuffle=False),
        ),
        val_evaluator=dict(type="CocoMetric", ann_file=val_ann,
                           metric=["bbox", "segm"], format_only=False),

        # ── optimiser ──────────────────────────────────────────────────────
        # Locked per Stage 1 report TABLE XV — SGD, lr=0.001, momentum=0.9, wd=0.0001
        optim_wrapper=dict(
            type="OptimWrapper",
            optimizer=dict(type="SGD",
                           lr=mc[f"phase{phase}_lr"],
                           momentum=mc["momentum"],
                           weight_decay=mc["weight_decay"]),
        ),

        # ── schedule ───────────────────────────────────────────────────────
        train_cfg=dict(type="IterBasedTrainLoop", max_iters=max_iter, val_interval=500),
        val_cfg=dict(type="ValLoop"),
        test_cfg=dict(type="TestLoop"),
        param_scheduler=[dict(type="LinearLR", start_factor=0.001,
                              by_epoch=False, begin=0, end=500),
                         dict(type="MultiStepLR", by_epoch=False,
                              milestones=[int(max_iter * 0.8)], gamma=0.1)],

        # ── runtime ────────────────────────────────────────────────────────
        default_hooks=dict(
            checkpoint=dict(type="CheckpointHook", by_epoch=False, interval=500,
                            save_best="segm_mAP", rule="greater"),
            logger=dict(type="LoggerHook", interval=50),
        ),
        work_dir=f"runs/maskrcnn/phase{phase}",
        default_scope="mmdet",
        env_cfg=dict(cudnn_benchmark=False,
                     mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                     dist_cfg=dict(backend="nccl")),
        vis_backends=[dict(type="LocalVisBackend")],
        visualizer=dict(type="DetLocalVisualizer",
                        vis_backends=[dict(type="LocalVisBackend")],
                        name="visualizer"),
        log_processor=dict(type="LogProcessor", window_size=50, by_epoch=False),
        log_level="INFO",
        load_from=None,
        resume=False,
    )

    return Config(cfg_dict)
```

**Stub test:** call `build_cfg(config, phase=1)` and `build_cfg(config, phase=2)` — both
must construct without error. Dataset registration is handled inside `build_cfg` via the
`train_dataloader` / `val_dataloader` data pipeline directly — no separate
`register_coco_instances()` call needed with MMDetection.

For the stub plumbing run, copy `data/stub/instances.json` to act as both train and val:

```bash
mkdir -p data/stub/train/images data/stub/val/images
cp data/stub/instances.json data/stub/train/annotations.json
cp data/stub/instances.json data/stub/val/annotations.json
cp data/stub/images/* data/stub/train/images/
cp data/stub/images/* data/stub/val/images/
```

---

## C2 — Two-Phase Training (stub plumbing, then real at CP1)

**File:** `src/models/maskrcnn/trainer.py` (training portion)

```python
import os
from mmengine.runner import Runner

def train(config: dict,
          train_ann: str = "data/splits/train/annotations.json",
          train_img: str = "data/splits/train/images",
          val_ann: str   = "data/splits/val/annotations.json",
          val_img: str   = "data/splits/val/images"):
    """
    Two-phase training:
      Phase 1 — backbone frozen, 5 000 iters  → runs/maskrcnn/phase1/
      Phase 2 — fully unfrozen, 20 000 iters  → runs/maskrcnn/phase2/
                loads phase-1 best checkpoint automatically.
    """
    # ── Phase 1 ────────────────────────────────────────────────────────────
    cfg1 = build_cfg(config, phase=1,
                     train_ann=train_ann, train_img=train_img,
                     val_ann=val_ann,     val_img=val_img)
    runner1 = Runner.from_cfg(cfg1)
    runner1.train()

    # ── Phase 2 — load phase-1 best weights ────────────────────────────────
    phase1_best = _find_best_checkpoint("runs/maskrcnn/phase1")
    cfg2 = build_cfg(config, phase=2,
                     train_ann=train_ann, train_img=train_img,
                     val_ann=val_ann,     val_img=val_img)
    cfg2.load_from = phase1_best   # explicit handoff — never re-downloads COCO weights
    cfg2.resume    = False
    runner2 = Runner.from_cfg(cfg2)
    runner2.train()

def _find_best_checkpoint(work_dir: str) -> str:
    """Returns the best checkpoint path saved by MMDetection's CheckpointHook."""
    best = os.path.join(work_dir, "best_segm_mAP.pth")
    final = os.path.join(work_dir, "iter_5000.pth")
    if os.path.exists(best):
        return best
    if os.path.exists(final):
        return final
    # fallback: pick the latest iter_*.pth
    candidates = sorted(
        [f for f in os.listdir(work_dir) if f.startswith("iter_") and f.endswith(".pth")],
        key=lambda f: int(f.split("_")[1].split(".")[0])
    )
    if candidates:
        return os.path.join(work_dir, candidates[-1])
    raise FileNotFoundError(f"No phase-1 checkpoint found in {work_dir}")
```

### C2a — Stub plumbing run

Override `max_iters` locally to ~50 iterations just to prove both phases execute and the
weight handoff works. **Do not commit this override.**

```python
import yaml, copy

config = yaml.safe_load(open("config.yaml"))

# Temporary stub override — NOT for real training
stub_config = copy.deepcopy(config)
stub_config["maskrcnn"]["phase1_epochs"] = 0.05   # ~50 iters
stub_config["maskrcnn"]["phase2_epochs"] = 0.05   # ~50 iters

train(stub_config,
      train_ann="data/stub/train/annotations.json",
      train_img="data/stub/train/images",
      val_ann="data/stub/val/annotations.json",
      val_img="data/stub/val/images")
```

**Verify the weight handoff:** after phase 1 finishes, confirm a checkpoint exists in
`runs/maskrcnn/phase1/`. Watch the phase-2 log — you must see it loading from that
checkpoint path, not downloading COCO weights from the internet.

### C4 — Real run (triggered at CP1)

Once Track A publishes `data/splits/`, run with the full config (no override):

```python
import yaml
config = yaml.safe_load(open("config.yaml"))
train(config)   # uses data/splits/ paths by default, full 5 000 + 20 000 iters
```

This is a long background job. Do not wait on it synchronously.

**Training output:** `runs/maskrcnn/phase2/best_segm_mAP.pth`

---

## C3 — Predictor (must match the Day-0 DetectionResult contract exactly)

**File:** `src/models/maskrcnn/predictor.py`

```python
import numpy as np
import cv2
from mmdet.apis import inference_detector, init_detector
from mmengine.config import Config
from src.pipeline.schemas import DetectionResult


class MaskRCNNPredictor:
    def __init__(self, weights_path: str, cfg: Config, class_names: list):
        """
        weights_path : path to best_segm_mAP.pth from phase-2 training
        cfg          : Config returned by build_cfg(config, phase=2)
        class_names  : list(config["classes"].values())  — must be in D00…D50 order
        """
        # Override test score threshold to match config
        cfg.model.test_cfg.rcnn.score_thr = cfg.model.test_cfg.rcnn.get(
            "score_thr", 0.05
        )
        self.model = init_detector(cfg, weights_path, device="cuda:0")
        self.class_names = class_names

    def predict_frame(self, frame_bgr: np.ndarray) -> list[DetectionResult]:
        """
        Returns list[DetectionResult] with severity={} — never filled here.
        Output shape is structurally identical to Track B's YOLOv11Predictor.
        """
        result = inference_detector(self.model, frame_bgr)
        instances = result.pred_instances

        if len(instances) == 0:
            return []

        H, W = frame_bgr.shape[:2]
        detections = []

        boxes   = instances.bboxes.cpu().numpy()    # (N, 4) XYXY absolute
        scores  = instances.scores.cpu().numpy()    # (N,)
        classes = instances.labels.cpu().numpy()    # (N,)
        masks   = instances.masks.cpu().numpy()     # (N, H, W) bool

        for i in range(len(instances)):
            mask_binary = masks[i].astype(np.uint8)  # (H, W) uint8, values 0/1
            mask_area   = int(mask_binary.sum())
            x1, y1, x2, y2 = boxes[i]

            detections.append(DetectionResult(
                bbox       = (float(x1), float(y1), float(x2), float(y2)),
                class_id   = int(classes[i]),
                class_name = self.class_names[int(classes[i])],
                confidence = float(scores[i]),
                mask_area  = mask_area,
                mask       = mask_binary,
                severity   = {},   # contract: never filled by predictor — Track D owns this
            ))

        return detections
```

**Critical cross-check with Lui (Track B):** run both predictors on the same stub image
and confirm these fields match exactly:

| Field | Expected |
|---|---|
| `bbox` | `tuple[float, float, float, float]`, XYXY absolute pixels |
| `mask.shape` | `(H, W)` matching input frame size |
| `mask.dtype` | `uint8` |
| `mask` values | `0` or `1` only |
| `severity` | `{}` always |
| `class_name` order | D00 → D50, same as `list(config["classes"].values())` |

---

## C5 — Post-training validation

Once C4's real weights exist:

1. Run `predictor.predict_frame()` on real test-split images.
2. Visually spot-check masks on irregular-shaped damage — alligator cracking (D20) and
   potholes (D40) — where two-stage segmentation is expected to outperform YOLO's
   prototype-mask approach (report §II-F-4, Table X: Mask R-CNN mask mAP 0.647 vs
   YOLACT 0.479).
3. Hand results to Track D (Ong) at CP3.

**C5 spot-check script** (prepare this while C4 trains in background):

```python
import cv2, yaml, glob
from src.models.maskrcnn.trainer import build_cfg
from src.models.maskrcnn.predictor import MaskRCNNPredictor

config     = yaml.safe_load(open("config.yaml"))
class_names = list(config["classes"].values())
cfg         = build_cfg(config, phase=2)
predictor   = MaskRCNNPredictor("runs/maskrcnn/phase2/best_segm_mAP.pth",
                                cfg, class_names)

# Spot-check on D20 (alligator crack) and D40 (pothole) test images
for img_path in glob.glob("data/splits/test/images/*.jpg")[:10]:
    frame   = cv2.imread(img_path)
    results = predictor.predict_frame(frame)
    for det in results:
        if det.class_name in ("D20", "D40"):
            print(f"{img_path} | {det.class_name} | conf={det.confidence:.2f} | "
                  f"mask_area={det.mask_area}")
```

---

## What to do while C4 trains in the background

Phase 2 alone is 20 000 iterations — will run for hours:

- Pick up Phase 9 float work (PRIVACY.md, disclaimer text)
- Help stress-test Track D's evaluation harness with fabricated Mask-R-CNN-shaped predictions
- Prepare the C5 visual spot-check script above in advance

---

## Track C summary checklist

- [ ] **C1:** stub folders created; `build_cfg()` builds both phase configs without error
- [ ] **C2a:** stub plumbing run (~50 iters); phase 2 visibly loads phase-1 checkpoint from log
- [ ] **C3:** predictor returns `list[DetectionResult]` with `severity={}`; shape cross-check with Lui confirmed
- [ ] **CP1 trigger received** → switch to `data/splits/` paths, launch C4 real training in background
- [ ] **C4:** `runs/maskrcnn/phase2/best_segm_mAP.pth` exists
- [ ] **C5:** visual spot-check on D20/D40 done; results handed to Ong at CP3
