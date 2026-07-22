# Segmentation Mask Quality Remediation Plan

## Document Status

- Status: Proposed for independent review
- Scope: Track A annotation quality and Track B YOLO11-seg compliance
- Implementation status: No remediation changes implemented yet
- Current branch: `track-b-yolov11`
- Evidence date: 2026-07-19

This plan addresses a mismatch discovered during Track B B5 visual validation:
the project methodology expects damage-shaped instance masks, but many source
annotations and YOLO predictions are rectangular or extremely coarse.

The next conversation should review this plan and its assumptions before any
dataset filtering, reannotation, retraining, or threshold tuning begins.

## 1. Methodology Requirement

The frozen project documents consistently define the task as instance
segmentation, not bounding-box-only object detection:

- `README.md` describes road-damage instance segmentation.
- `DAY0_CONTRACT.md` requires every `DetectionResult` to contain an `(H, W)`
  binary mask matching the input frame and a pixel-based `mask_area`.
- `TRACK_B_LUI_yolov11.md` requires B5 to visually verify reasonable masks,
  especially masks following thin longitudinal cracks without stretching or
  breaking.
- `IMPLEMENTATION_PLAN.md` specifies segmentation COCO evaluation, mask IoU,
  mask-based precision/recall/F1, and predicted-mask RLE conversion.
- `INTEGRATION_CHECKPOINTS.md` converts ground-truth polygons to binary masks
  and performs one-to-one mask matching.
- Track D severity uses mask pixel area. A rectangular pseudo-mask can
  overestimate the damaged area and distort severity.

Expected visualization for one damage instance:

1. A binary or translucent mask following the visible damaged region.
2. A separate bounding box enclosing that mask.
3. A class label and confidence score.

The bounding box is expected, but it must not define the segmentation shape.

## 2. Current Evidence

### 2.1 B4 training execution

The corrected Track B run is technically successful:

- Model: `yolo11m-seg.pt`
- Optimizer: AdamW
- Initial learning rate: `0.001`
- Image size: 640
- Batch size: 16
- Epochs: 50/50 completed
- Final/best epoch: 50
- All recorded losses and metrics: finite
- Required artifacts: present
- Runtime: approximately 3.94 hours on NVIDIA L4
- Best validation mask mAP50: `0.2210`
- Best validation mask mAP50-95: `0.0900`
- Best validation mask precision: `0.2147`
- Best validation mask recall: `0.2885`

The run passes `python scripts/check_yolov11_run.py`. This proves stable model
training and artifact production, but not compliance with the intended mask
geometry.

### 2.2 B5 visual finding

The ten-image B5 sample showed both masks and boxes. Several masks filled most
or all of their boxes instead of following visible road damage. The sample also
contained clear false positives and at least one false negative.

The renderer uses `result.masks.data` directly for the red overlay. It does not
fill the predicted bounding box as a substitute for a mask. Confidence
threshold `0.25` controls whether a detection appears; it cannot convert a
rectangular mask into a damage-shaped mask.

### 2.3 Full split geometry audit

Observed polygon counts:

| Split | Polygons | Exact rectangles | Five-point polygons |
|---|---:|---:|---:|
| Train | 11,280 | 3,938 (34.91%) | 11,228 (99.54%) |
| Validation | 2,394 | 808 (33.75%) | 2,391 (99.87%) |
| Test | 2,421 | 864 (35.69%) | 2,399 (99.09%) |
| Total | 16,095 | 5,610 (34.85%) | 16,018 (99.52%) |

An exact rectangle is currently defined as four unique points whose polygon
area equals its COCO bounding-box area. Five listed points commonly represent
four corners plus a repeated closing point, but vertex count alone is not a
sufficient quality decision. Non-rectangular five-point polygons may still be
coarse trapezoids or pentagons rather than useful damage contours.

### 2.4 Current conclusion

- B4 engineering execution: pass.
- B5 qualitative mask acceptance: not passed.
- CP2 handoff as a methodology-compliant segmentation model: not ready.
- Primary suspected issue: source annotation geometry.
- Learning rate, confidence threshold, and preview rendering are not the
  identified causes of rectangular mask shape.

## 3. Non-Goals And Guardrails

Do not perform these actions before the annotation audit and team decision:

- Do not retrain with the same labels.
- Do not change the stable `lr0: 0.001` as a mask-shape fix.
- Do not tune confidence on test images to hide poor masks.
- Do not remove every five-point polygon automatically.
- Do not treat a successful 50-epoch run as proof of semantic mask quality.
- Do not hand the current weights to CP2 as the final segmentation model.
- Do not silently reinterpret rectangular polygons as genuine contours.

Preserve the current B4 weights, logs, metrics, and B5 previews as diagnostic
evidence. They are useful for comparing the corrected dataset later.

## 4. Recommended Resolution

Retain the original instance-segmentation methodology and correct the dataset
before retraining. This is preferred over rewriting the project as object
detection.

Target flow:

```text
Audited source annotations
        -> genuine damage-shaped masks
        -> Track A merge and split
        -> YOLO-seg conversion
        -> Track B retraining
        -> ground-truth/prediction B5 review
        -> CP2 segmentation evaluation
```

## 5. Phased Implementation

### Phase 1 - Source-Level Annotation Audit

Goal: determine which original Roboflow source and split contributed genuine,
coarse, or box-derived masks.

Tasks:

1. Audit `data/raw/uag_road_damage`, `mithun_road_damage`, and
   `finder_road_damage` separately.
2. Report per source, split, and class:
   - annotation and polygon counts;
   - vertex-count distribution;
   - exact rectangle rate;
   - polygon-area/bounding-box-area distribution;
   - missing, invalid, empty, and out-of-frame polygons.
3. Render a reproducible ground-truth gallery for each source and class.
4. Inspect the corresponding Roboflow project/version metadata where
   available to determine whether the project was annotated for detection or
   segmentation.
5. Record source provenance in a machine-readable report.

Deliverables:

- `outputs/reports/segmentation_source_audit.json`
- `outputs/reports/segmentation_source_audit.md`
- `outputs/segmentation_gt_review/<source>/<class>/...`

Exit gate:

- A reviewer can identify which source datasets contain meaningful contours.
- No dataset is accepted or rejected using vertex count alone.

### Phase 2 - Annotation Strategy Decision

Choose one path based on Phase 1 evidence.

#### Path A - Curate existing genuine masks

Use this path if at least one source contains trustworthy damage contours.

1. Retain approved annotations and their images.
2. Exclude or separately remediate box-derived annotations.
3. Recalculate class counts and rare-class coverage.
4. Document the resulting dataset composition and licenses.

#### Path B - Create corrected masks

Use this path if the source data contains boxes or unusably coarse polygons.

1. Use existing boxes as prompts for an assisted segmentation tool.
2. Require human correction and approval of every accepted mask.
3. Preserve class labels and source provenance.
4. Review rare classes separately instead of relying on automated output.
5. Export reviewed annotations as valid COCO polygon or RLE masks.
6. Disclose assisted annotation in the methodology.

Fully automatic box-to-mask conversion without human verification must be
treated as pseudo-labeling, not ground truth.

#### Path C - Revise to object detection

Use only if genuine masks cannot be obtained within project constraints.

This path does not preserve the original proposal. It requires explicit team
and supervisor approval plus changes to:

- model definitions;
- bbox rather than segmentation evaluation;
- mask-area severity scoring;
- predictor and integration contracts;
- report claims and visual outputs.

Exit gate:

- The team records one approved path and its methodology implications before
  code or data changes begin.

### Phase 3 - Strengthen Track A Data Quality

Goal: prevent syntactically valid but semantically unsuitable masks from
reaching model training again.

Proposed changes:

1. Preserve source provenance during merging, either in COCO extension fields
   or a sidecar manifest keyed by merged image and annotation IDs.
2. Add a segmentation-quality audit command.
3. Generate deterministic ground-truth overlays before splitting/training.
4. Flag exact box-like masks for human review.
5. Validate polygon bounds, finite coordinates, nonzero area, and rasterized
   mask content.
6. Report geometry distributions by source and class.
7. Require an explicit review decision before publishing CP1.

Likely files:

- `src/data/merger.py`
- `scripts/check_segmentation_quality.py`
- `tests/test_segmentation_quality.py`
- `TRACK_A_SJL_data_pipeline_baseline.md`

Important: exact rectangles may be flagged, but quality acceptance must use
the underlying image and ground-truth overlay rather than a universal numeric
rule.

Exit gate:

- Corrected COCO annotations visibly follow representative road-damage shapes.
- Dataset counts, provenance, exclusions, and class imbalance are documented.
- Train/validation/test splits are regenerated with no leakage.

### Phase 4 - Regenerate Track B Inputs

Goal: train YOLO11m-seg only after corrected CP1 annotations are published.

Tasks:

1. Regenerate YOLO labels from corrected COCO annotations.
2. Run `scripts/check_yolo_dataset.py`.
3. Render YOLO-label ground-truth overlays before training.
4. Compare a sample of COCO and YOLO rasterized masks for conversion parity.
5. Confirm class distribution and rare-class limitations.

Keep these training settings unless a separate reviewed experiment justifies
change:

- Model: YOLO11m-seg
- Image size: 640
- Batch size: 16
- Optimizer: AdamW
- Initial learning rate: `0.001`
- Epochs: 50

Exit gate:

- COCO masks and converted YOLO masks are visually and numerically equivalent.
- Representative masks follow defects rather than bounding boxes.

### Phase 5 - Harden Predictor And B5

Goal: make B5 a real qualitative acceptance gate instead of a file-existence
check.

Proposed predictor safeguards:

1. Guarantee `detection.mask.shape == frame.shape[:2]`.
2. Resize masks with nearest-neighbor interpolation when required.
3. Add a non-square-frame contract test.
4. Keep the predicted box separate from the predicted mask.

Proposed B5 changes:

1. Show the original image, ground truth, prediction, and combined comparison.
2. Use different colors for ground truth and prediction.
3. Sample by class and annotation presence, not the first ten filenames.
4. Include both positive and negative images.
5. Display confidence, class, mask IoU, and match status.
6. Label false positives and false negatives.
7. Report mask-area/bounding-box-area ratio as a diagnostic, not a standalone
   acceptance rule.
8. Save the sampling manifest and summary for reproducibility.

Likely files:

- `src/models/yolov11/predictor.py`
- `src/models/yolov11/spot_check.py`
- `tests/test_yolov11_predictor.py`
- `tests/test_yolov11_spot_check.py`
- `scripts/track_b_status.py`
- `TRACK_B_LUI_yolov11.md`

B5 visual acceptance criteria:

- Thin crack masks follow the visible crack direction and width.
- Pothole/alligator masks cover irregular damaged regions.
- Boxes enclose the masks without substituting for them.
- Clean-road negatives are not dominated by detections.
- Ground-truth and predicted geometry can be compared directly.
- Known failures and rare-class limitations are documented.

### Phase 6 - Retrain And Re-evaluate

Tasks:

1. Archive the current B4 run as the coarse-label diagnostic baseline.
2. Train from pretrained YOLO11m-seg weights on corrected labels.
3. Require finite losses and complete artifact verification.
4. Run the strengthened B5 review.
5. Select any operating confidence threshold on validation data only.
6. Lock the threshold before final test evaluation.
7. Run CP2 mask AP, mask IoU, precision, recall, F1, per-class AP, and
   batch-one GPU FPS.
8. Recompute severity using corrected mask area.

Exit gate:

- B4 execution passes.
- B5 shape review passes.
- CP2 produces a reproducible segmentation result row.
- The report distinguishes validation decisions from held-out test results.

## 6. Acceptance Matrix

| Gate | Required evidence | Current state |
|---|---|---|
| Methodology contract | Binary damage-shaped masks plus boxes | Defined |
| B4 execution | Stable 50-epoch run and valid artifacts | Passed |
| Source annotation quality | Per-source audit and GT galleries | Pending |
| Corrected CP1 | Approved masks, provenance, no leakage | Pending |
| COCO-to-YOLO parity | Equivalent rasterized masks | Pending |
| Predictor contract | Mask matches original frame dimensions | Partially tested |
| B5 qualitative quality | GT/prediction comparison passes | Not passed |
| CP2 evaluation | Complete segmentation metrics and FPS | Pending |

## 7. Risks

### High

- Original datasets may contain no genuine instance masks.
- Correcting annotations may require substantial human effort.
- Rare classes may remain too small for reliable training or evaluation.
- Existing Track B weights may not be usable as the final model.

### Medium

- Removing unsuitable sources may reduce dataset size and class coverage.
- Assisted annotation may introduce systematic boundary bias.
- A model trained on corrected masks may produce different performance from
  the current reported B4 metrics.

### Controlled

- The training launcher and stability correction have already been validated.
- Current artifacts are preserved as a reproducible diagnostic baseline.
- The annotation issue was detected before CP2 and final report integration.

## 8. Decisions Required Before Implementation

1. Does the original proposal require genuine pixel-level instance masks?
   Available project documents indicate yes.
2. Which raw sources contain acceptable masks?
3. If none do, will the team reannotate, obtain another dataset, or formally
   revise the methodology?
4. Who approves ground-truth mask quality?
5. What evidence must be retained for the report and reproducibility package?
6. How will rare classes be handled without overstating results?

## 9. Independent Review Checklist

A new conversation reviewing this plan should verify:

1. Whether the methodology evidence truly requires damage-shaped masks.
2. Whether the geometry audit correctly distinguishes exact rectangles from
   other five-point polygons.
3. Whether source-level provenance can be recovered from `data/raw`.
4. Whether the proposed data-quality gates avoid arbitrary filtering.
5. Whether assisted annotation is scientifically defensible and adequately
   disclosed.
6. Whether B5 acceptance criteria are measurable and reproducible.
7. Whether any proposed code change exceeds what is necessary.
8. Whether CP2/CP4 metrics remain valid after the dataset correction.

Suggested review prompt:

```text
Read SEGMENTATION_MASK_QUALITY_REMEDIATION_PLAN.md and the referenced project
methodology/track documents. Review the plan critically without editing files.
Check whether the evidence supports true damage-shaped instance masks, whether
the proposed remediation is methodologically defensible, and whether any step
is missing, unnecessary, or risks data leakage. Report findings by severity
with file/section references.
```

## 10. Immediate Next Step

Run the Phase 1 source-level audit on a CPU node and review representative
ground-truth overlays. Do not allocate another GPU or retrain until the team
accepts an annotation strategy.
