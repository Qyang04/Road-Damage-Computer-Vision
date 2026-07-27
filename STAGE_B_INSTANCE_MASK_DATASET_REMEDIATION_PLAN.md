# Stage-B Instance-Mask Dataset Remediation Plan

**Status:** Required before any further final-model training or scientific evaluation
**Created:** 2026-07-27
**Applies to:** YOLOv11-seg, Mask R-CNN, and MiT-B0–Mask2Former
**Current dataset:** Six-class Stage-B-labelled split under `data/splits/`

## 1. Decision

To obtain genuinely accurate instance masks, training must stop until the
dataset is repaired. No model setting, threshold change, hyperparameter tuning,
or additional epoch can recover object boundaries that were supplied as
rectangular or quadrilateral training targets.

The current completed runs must be retained as **mixed/weak-label engineering
baselines**, not treated as final scientific results.

This remediation will be performed incrementally. No source, annotation,
checkpoint, or output will be deleted automatically. Each destructive or
dataset-changing phase requires review of the preceding evidence and an
explicit decision.

## 2. Why Remediation Is Required

The current six-class dataset combines three different sources:

| Source | Classes contributed | Current concern |
|---|---|---|
| Kaggle Rome/Sacrofano | Pothole, Manhole | Its COCO file is bbox-only. Four-point quadrilaterals from YOLO labels are attached as COCO `segmentation` targets. These are not verified pixel-accurate instance masks. |
| RDD Dataset 11 v2 | Pothole, Alligator Crack, Patch | The reviewed split contains rectangle-like filled masks, especially for Patch. Non-rectangular annotations have not yet been separated from box-derived annotations. |
| Pothole-Mix | Pothole, Alligator Crack, Longitudinal Crack, Transverse Crack | It provides pixel-level semantic masks, but the pipeline manufactures instances through connected-component contour extraction and seven-pixel dilation. The resulting instance identity and geometry require verification. |

The old UAG/Mithun/Finder pipeline is no longer used. RDD Dataset 11 v2 is a
different Roboflow dataset and is explicitly included by the current Track-A
pipeline.

The implementation evidence is located in:

- `config.yaml`
- `scripts/prepare_dataset.sh`
- `src/data/kaggle_prepare.py`
- `src/data/pothole_mix_prepare.py`
- `src/data/merge_sources.py`
- `src/data/coco_to_yolo.py`

The current implementation plan already requires this gate:

- `MIT_MASK2FORMER_IMPLEMENTATION_PLAN.md`, Section 5.1/5.2: the final
  Stage-B dataset must be separately audited and verified.
- Phase 4: full training cannot start from box-like labels.
- Exit gate `M2F-CP4`: train/validation/test instance masks must pass machine
  checks and human review.

The current dataset was named Stage B, but its mask evidence does not satisfy
that Stage-B quality gate.

## 3. Current Model-Run Classification

Preserve these runs:

- `runs/yolov11/road_damage_seg`
- `runs/maskrcnn/phase2`
- `runs/mit_mask2former/stage_b_full_v2_val_fp16`

They must be labelled:

> Mixed/weak-label engineering baseline trained on unverified mask geometry.
> Metrics measure agreement with the supplied annotations and must not be
> interpreted as pixel-accurate boundary performance.

Do not:

- delete these runs before archiving their manifests and key results;
- present them as final model comparisons;
- tune them further;
- resume their checkpoints on a corrected dataset;
- use their test metrics to choose thresholds or hyperparameters.

Corrected-dataset training must start from the appropriate generic pretrained
initialization, not from these weak-label heads.

## 4. Remediation Sequence

### Phase R0 — Freeze Current State

**Purpose:** Preserve reproducibility before changing data.

Record:

- current Git commit;
- train/validation/test annotation SHA-256 hashes;
- `dataset.yaml` hash;
- class order and category IDs;
- image and annotation counts per split;
- existing model checkpoint paths and hashes;
- current evaluation report paths;
- environment manifests used by each model.

**Exit gate R0**

- Evidence manifest exists.
- Current weak-label runs are clearly marked.
- No current artifact is mistaken for the corrected Stage-B result.

### Phase R1 — Read-Only Annotation Audit

**Purpose:** Measure the exact problem before changing anything.

Audit:

- `data/splits/train/annotations.json`
- `data/splits/val/annotations.json`
- `data/splits/test/annotations.json`

Report per split and per class:

- image count;
- annotation count;
- zero-instance image count;
- polygon vertex-count distribution;
- four-vertex polygon count;
- exact axis-aligned bbox-shaped mask count;
- near-rectangular mask count;
- mask-area-to-bbox-area coverage distribution;
- invalid, empty, self-intersecting, or out-of-bounds polygons;
- number of disconnected components where measurable;
- instance-count distribution per image;
- images exceeding Mask2Former query capacity;
- representative machine-selected good and suspicious examples.

Generate review galleries containing:

- typical examples per class;
- dense examples per class;
- exact rectangles;
- near rectangles;
- low-coverage masks;
- high-instance images;
- deterministic unflagged, non-four-vertex samples from every available split
  and class, with four reserved per class when at least 12 previews are
  requested and the candidate pool permits.

This phase is read-only. It must not rewrite annotations or delete files.

**Exit gate R1**

- Machine-readable JSON report exists.
- Human-readable Markdown summary exists.
- Review galleries exist.
- Suspicious annotation IDs and image IDs are recorded.
- No quarantine decision is made without this evidence.

### Phase R2 — Restore and Preserve Provenance

**Purpose:** Make every retained annotation traceable to its source.

The current merger uses `source_name` while processing but does not preserve it
in final COCO image or annotation records. The corrected pipeline must retain:

- source dataset name;
- source version;
- original image ID/file name;
- original annotation ID;
- preparation/conversion method;
- original annotation type;
- whether geometry was transformed;
- source licence/citation reference.

Where the current split lacks provenance, reconstruct it using, in priority
order:

1. raw source files and original IDs;
2. prepared-source manifests;
3. deduplication logs;
4. exact image hashes;
5. perceptual hashes as an explicitly labelled fallback.

Image-ID ranges may help investigation but are not accepted as final provenance
proof.

**Exit gate R2**

- Every retained image and annotation has a documented source.
- Provenance reconstruction confidence is recorded.
- Unresolved records are quarantined rather than silently accepted.

### Phase R3 — Source- and Class-Specific Quarantine

**Purpose:** Separate trustworthy masks from unsupported geometry.

#### Kaggle policy

- Exclude Kaggle-derived annotations from instance-segmentation training unless
  a genuine pixel-level source annotation can be produced.
- Do not convert bounding boxes or four-point quadrilaterals into claimed
  pixel-accurate masks.
- Kaggle data may be retained separately for object-detection experiments, but
  it must not enter the shared instance-segmentation benchmark.

#### RDD Dataset 11 v2 policy

- Quarantine exact and near-rectangular annotations selected by the audit.
- Review non-rectangular annotations before retaining them.
- Do not remove the entire source automatically; make the decision from the
  source/class audit.
- Patch requires particular scrutiny because it is contributed only by RDD in
  the current pipeline and reviewed Patch masks are rectangle-heavy.

#### Pothole-Mix policy

- Retain only image/mask pairs with verified alignment and correct manual class.
- Compare raw semantic masks against converted polygons.
- Quantify geometry change caused by dilation and contour simplification.
- Freeze an explicit instance definition.

The current converter creates one annotation per foreground blob. This can
produce very high instance counts, such as 131 Alligator Crack components in
one image. Before acceptance, decide whether:

1. every connected component is a separate instance; or
2. components belonging to one damage region form one instance.

This decision must be consistent across the dataset and documented in the
methodology. It must not be chosen merely to improve metrics or fit the current
100-query model.

**Exit gate R3**

- Every annotation is classified as retained, quarantined, or rejected.
- Decisions include an evidence reason.
- No irreversible deletion has occurred.
- Source/class retention counts are known.

### Phase R4 — Freeze a Defensible Taxonomy

**Purpose:** Train only classes supported by genuine instance masks.

Current six-class assessment:

| Class | Current support | Required decision |
|---|---|---|
| Pothole | Mixed across Kaggle, RDD, and Pothole-Mix | Retain only verified pixel masks or acquire a clean replacement source. |
| Manhole | Kaggle-only in the current pipeline | Acquire genuine instance masks or remove from the instance-segmentation taxonomy. |
| Alligator Crack | Mixed RDD and Pothole-Mix | Retain only verified masks after the connected-component policy is frozen. |
| Patch | RDD-only in the current pipeline | Acquire/reannotate genuine masks or remove from the taxonomy. |
| Longitudinal Crack | Pothole-Mix-only | Verify instance definition and obtain enough independent examples. |
| Transverse Crack | Pothole-Mix-only | Verify instance definition and obtain enough independent examples. |

If genuine Manhole and Patch masks cannot be obtained, the scientifically
honest decision is to remove those classes temporarily. Invalid masks must not
be retained merely to preserve a six-class claim.

Class-support requirements must be frozen before training. Rare classes must
either receive more independently annotated examples or have their statistical
limitations stated explicitly.

**Exit gate R4**

- Final class list and order are frozen.
- Each class has a valid source and annotation method.
- Train/validation/test support counts are recorded.
- Unsupported classes are removed or explicitly blocked.

### Phase R5 — Construct Verified Stage B

**Purpose:** Create the actual final instance-segmentation dataset.

Required properties:

- citable source and stable reference;
- academic-use-compatible licence;
- documented annotation method;
- image- and annotation-level provenance;
- no known bbox-derived masks;
- no silent box-to-mask conversion;
- consistent instance definition;
- valid COCO polygon/RLE geometry;
- no train/validation/test identity leakage;
- source-aware and duplicate-aware splitting;
- frozen class mapping;
- frozen hashes and dataset version;
- adequate support for each retained class;
- query-capacity compatibility or an evidence-based model adjustment.

Machine-review requirements:

- all invalid geometry checks pass;
- all exact/near-rectangle flags are resolved;
- all source/class counts reconcile;
- all image paths resolve;
- all category mappings agree across COCO, YOLO, configuration, and model
  heads.

Human-review requirements:

- review every machine-flagged annotation;
- review at least 50 random overlays per retained class across the available
  splits;
- review typical, dense, small-object, occluded, and difficult cases;
- compare raw mask, COCO ground truth, transformed ground truth, and YOLO
  conversion for representative samples.

**Exit gate R5**

- Machine and human review pass.
- Dataset manifest and hashes are frozen.
- The corrected dataset receives a new name and run namespace.
- No previous weak-label metric is carried forward as a Stage-B result.

### Phase R6 — Regenerate All Model Inputs

From the single verified COCO source:

1. regenerate train/validation/test splits;
2. regenerate YOLO segmentation label files;
3. regenerate `data/splits/dataset.yaml`;
4. update the canonical class configuration;
5. validate YOLO polygon labels;
6. validate Mask R-CNN COCO loading and transformed masks;
7. validate MiT–Mask2Former loading and transformed masks;
8. check maximum instances per image against query capacity;
9. freeze the generated artifact hashes.

All three models must consume the exact same images, annotations, class order,
and split identities.

**Exit gate R6**

- Cross-format class and annotation counts agree.
- Conversion galleries show no geometric corruption.
- Dataset gates pass for all three model stacks.

### Phase R7 — Controlled Overfit Proof

**Purpose:** Prove the models can learn genuine contours before full training.

Build a balanced 20–50 image subset that:

- represents every retained class;
- contains genuine irregular masks;
- includes small and difficult instances;
- remains within the declared query-capacity policy.

For each model:

1. start from its generic pretrained initialization;
2. overfit the same controlled subset;
3. verify finite losses and gradients;
4. generate prediction-versus-ground-truth overlays;
5. confirm predictions visibly approach the actual contours rather than only
   bounding extents.

**Exit gate R7**

- YOLOv11-seg overfit proof passes.
- Mask R-CNN overfit proof passes.
- MiT–Mask2Former overfit proof passes.
- Human visual review signs off the predicted contour behaviour.

No full run starts if this phase fails.

### Phase R8 — Fresh Full Training

Run models sequentially against the same verified dataset:

1. YOLOv11-seg;
2. Mask R-CNN;
3. MiT-B0–Mask2Former.

Requirements:

- new work directories and dataset names;
- no resume from weak-label checkpoints;
- same frozen split and class order;
- environment and configuration manifests;
- validation-only checkpoint selection;
- best and last checkpoints retained;
- training logs and hashes recorded;
- no test-based tuning.

MiT-B1 or any topology-loss contribution remains blocked until the plain
MiT-B0 baseline passes.

### Phase R9 — Final Evaluation

Select checkpoints and operating points using validation data only. Evaluate
the frozen test set once after all decisions are locked.

Report:

- mask mAP50–95 as the primary accuracy metric;
- mask AP50;
- per-class AP and recall;
- bbox metrics separately from mask metrics;
- precision–recall behaviour;
- FPS and latency under a documented setup;
- peak VRAM;
- representative successes and failures;
- results for small, medium, and large objects where supported;
- rare-class and source limitations.

The model comparison is valid only when all models use identical verified
ground truth and evaluation settings.

## 5. Explicit Non-Solutions

The following actions will not solve the current problem:

- training for more epochs;
- changing confidence or IoU thresholds;
- increasing image size;
- changing augmentation;
- tuning learning rate;
- using a larger backbone;
- converting bounding boxes into filled masks;
- relabelling four-point box polygons as “real segmentation”;
- selecting visually attractive examples while hiding failures;
- removing every four-point polygon without source/class review;
- resuming the existing weak-label checkpoints on corrected data.

## 6. Immediate Next Action

The **Phase R1 read-only auditor is implemented** in:

- `src/data/stage_b_mask_audit.py`
- `src/data/stage_b_mask_artifacts.py`
- `scripts/audit_stage_b_masks.py`
- `tests/test_stage_b_mask_audit.py`

Run it on HPC from the repository root in an environment containing the project
requirements:

```bash
python scripts/audit_stage_b_masks.py \
  --splits-dir data/splits \
  --output-dir outputs/stage_b_mask_audit_stage_b_v1 \
  --samples-per-class 12 \
  --query-capacity 100
```

The output directory must be new and outside `data/splits`. The command
produces:

1. `audit_report.json`;
2. `summary.md`;
3. `manifest.json`;
4. deterministic per-class previews under `galleries/`;
5. suspicious image and annotation IDs;
6. no annotation rewrite, quarantine, deletion, or training.

R1 is not complete until the real HPC report and galleries are reviewed.
After that review, proceed to provenance reconstruction and quarantine one
approved source/class decision at a time.

## 7. Current Progress

| Area | Status |
|---|---|
| YOLOv11-seg integration | Engineering implementation and full weak-label run completed |
| Mask R-CNN integration | Engineering implementation and weak-label training/evaluation completed or in final evaluation |
| MiT-B0–Mask2Former integration | Environment, backbone, model, data loading, overfit, full weak-label training, predictor, and evaluation completed |
| Current dataset mask quality | Failed final Stage-B acceptance |
| R1 audit implementation | Completed and verified locally; real HPC execution/review pending |
| Final scientific model comparison | Blocked |
| Next gate | Run R1 against the real HPC `data/splits` and review its evidence |

## 8. Final Success Condition

The remediation is complete only when:

- all retained masks represent defensible object contours;
- source, version, licence, and annotation method are recorded;
- instance identity is consistently defined;
- all three model pipelines consume the same frozen dataset;
- controlled overfit proves contour learning;
- fresh full runs finish without using weak-label checkpoints;
- final validation/test reports and visual galleries exist;
- conclusions acknowledge class imbalance and annotation limitations;
- no result trained on rectangular or unverified masks is presented as the
  final instance-segmentation result.
