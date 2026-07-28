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

The final taxonomy scope is now frozen to three crack classes, in this order:

1. `Alligator Crack`
2. `Longitudinal Crack`
3. `Transverse Crack`

This is a scope decision, not an assertion that R4 has passed. Each retained
class must still pass the mask-method and support requirements below before
training data is constructed.

| Class | Current support | Decision |
|---|---|---|
| Pothole | No currently accepted instance-mask source | Removed from the final taxonomy. The 625 selected Pothole pairs remain preserved as rejected evidence, not training data. |
| Manhole | Kaggle-only bbox-derived masks | Removed from the final taxonomy. |
| Alligator Crack | Pothole-Mix remains under review; RDD rejected | Retained in scope, conditional on a frozen instance definition and valid masks. |
| Patch | RDD-only mixed/coarse masks | Removed from the final taxonomy. |
| Longitudinal Crack | Pothole-Mix-only, 50 selected pairs | Retained in scope, conditional on class-purity review and adequate independent support. |
| Transverse Crack | Pothole-Mix-only, 305 selected pairs | Retained in scope, conditional on class-purity review and adequate independent support. |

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

R1, provenance reconstruction, the initial R3 dry run, the class-stratified
RDD review, the evidence-bound RDD decision, the Pothole-Mix raw audit, and the
three-class taxonomy decision have now been executed against the frozen
Stage-B evidence. The taxonomy decision recorded 5,155 rejected annotations,
3,273 quarantined annotations, and 1,072 annotations newly changed to rejected.
The Pothole-Mix audit verified:

- all 1,016 selected image-mask pairs are readable and dimension-aligned;
- 980 filename-exact pairs and 36 Pothole alias pairs;
- 36 Alligator Crack, 50 Longitudinal Crack, 625 Pothole, and 305
  Transverse Crack pairs;
- genuine pixel masks, but no instance identities;
- 31 of 36 Alligator masks above the 100-component query capacity;
- sampled class-purity, missing-target, and Pothole-alias alignment failures.

The reviewed evidence archive SHA-256 is:

```text
704f3f5d2b7d467dd4fd50d915ca398772fa6fee4bb4f1602cc33a28694a50ea
```

The final taxonomy scope is now the three crack classes. The read-only,
source-level comparison of all 391 selected crack pairs has now been completed
and visually reviewed:

- 391 crack pairs were compared and 625 Pothole pairs remained excluded;
- the current seven-pixel conversion was accepted for these three classes;
- each external contour after seven-pixel elliptical dilation and minimum-area
  filtering is explicitly defined as one **proxy instance**;
- this is semantic-mask-derived supervision, not human-labelled instance
  identity;
- five converted Alligator Crack masks exceed the 100-query capacity and must
  be quarantined from the candidate dataset;
- 51 pairs with dropped raw pixels remain review-flagged, but are not silently
  rejected by this decision.

That policy has now been frozen against the exact reviewed evidence:

- 386 crack pairs are candidates;
- five Alligator Crack pairs are quarantined above the 100-query capacity;
- 51 candidates retain a dropped-raw-pixel review flag;
- no dataset was constructed or changed;
- the training-ready gate remains closed.

The complete original Pothole-Mix archive is now also frozen as evidence:

```text
bytes: 3556279570
sha256: 7b95ff42fcd00db1136bb6e1f8b81a9d436e489409655cdfff698fd5b988d74e
members: 8739
files: 8681
splits: testing, training, validation
subdatasets: cnr-road-dataset, crack500, cracks-and-potholes-in-road,
             edmcrack600, gaps384, pothole600
```

The selected archive does not retain these original identities. The immediate
action is therefore exact image-plus-mask hash reconstruction against the
complete original archive:

```bash
python scripts/reconstruct_pothole_mix_candidate_provenance.py \
  --selected-archive \
    data/raw/pothole_mix_selected_v1/selected_bundle.zip \
  --selected-archive-sha256 \
    78459b935e031f5a5a1e5d82f3c02b23be3c762ea01837ae5785e3ac259cd304 \
  --original-archive \
    data/raw/pothole_mix_original_v1/original_bundle.zip \
  --original-archive-sha256 \
    7b95ff42fcd00db1136bb6e1f8b81a9d436e489409655cdfff698fd5b988d74e \
  --selected-audit-report \
    outputs/pothole_mix_selected_audit_v1/audit_report.json \
  --comparison-report \
    outputs/pothole_mix_crack_conversion_comparison_v1/comparison_report.json \
  --conversion-policy-manifest \
    outputs/pothole_mix_conversion_policy_decision_v1/conversion_policy_decision_manifest.json \
  --conversion-policy-manifest-sha256 \
    5b444d98a6de96d7a3bdc41523130e1d4e495f66e696add6b2b3092566bfc4c4 \
  --output-dir outputs/pothole_mix_candidate_provenance_v1
```

A candidate resolves only when exact image SHA-256 and exact mask SHA-256
identify one original split/subdataset pair. Filename-only matches are not
accepted. Duplicate exact pairs remain ambiguous and missing exact pairs remain
unresolved. Neither archive is extracted or rewritten.

The Colab execution passed completely:

```text
candidate pairs: 386
resolved: 386
ambiguous: 0
unresolved: 0
unique selected pairs: 386
unique original pairs: 386
provenance report sha256:
  2ad843e56e0cb61f955b1fd0e424a2790867a4383159982a932eb8e510f6014b
provenance evidence archive sha256:
  3b54c596ca6cb78813808de694a3a57dd880baba42ff0830ac24961a900325d2
```

The recovered original split cannot be reused unchanged because Alligator
Crack has no validation support:

| Class | Original training | Original validation | Original testing |
|---|---:|---:|---:|
| Alligator Crack | 7 | 0 | 24 |
| Longitudinal Crack | 38 | 7 | 5 |
| Transverse Crack | 224 | 42 | 39 |

A blind random re-split was also blocked because exact provenance alone does
not rule out near-identical road frames. The read-only perceptual-duplicate
candidate audit has now completed:

```text
candidate images: 386
exact duplicate image groups: 0
perceptual near-duplicate candidate pairs: 3
cross-split perceptual candidate pairs: 1
split audit report sha256:
  42894ceb3cfce1fefa4a72bde91385321fee3ecd1712e6a6fb5330560f132a81
split audit evidence archive sha256:
  307d0466c8efe31ef183df52d8428b8a093bd87f70010d65ce954cdfdc85c62f
```

All three candidate pairs were visually reviewed as genuine same-scene pairs.
The following scene groups are frozen and must remain within one final split:

- Longitudinal Crack: `096` and `097`;
- Transverse Crack: `154` and `521`;
- Transverse Crack: `248` and `252`.

The evidence-bound three-class constructor is now implemented. It creates a new
versioned dataset, applies a deterministic class-stratified 70/15/15 group-aware
split, regenerates COCO and YOLO inputs from the accepted proxy-instance rule,
validates their class mappings, records hashes and provenance, and leaves
`data/splits` unchanged:

```bash
python scripts/build_pothole_mix_three_class_dataset.py \
  --selected-archive \
    data/raw/pothole_mix_selected_v1/selected_bundle.zip \
  --selected-archive-sha256 \
    78459b935e031f5a5a1e5d82f3c02b23be3c762ea01837ae5785e3ac259cd304 \
  --conversion-policy \
    outputs/pothole_mix_conversion_policy_decision_v1/conversion_policy_decision_manifest.json \
  --conversion-policy-sha256 \
    5b444d98a6de96d7a3bdc41523130e1d4e495f66e696add6b2b3092566bfc4c4 \
  --provenance-report \
    outputs/pothole_mix_candidate_provenance_v1/provenance_report.json \
  --provenance-report-sha256 \
    2ad843e56e0cb61f955b1fd0e424a2790867a4383159982a932eb8e510f6014b \
  --split-audit-report \
    outputs/pothole_mix_candidate_split_audit_v1/split_audit_report.json \
  --split-audit-report-sha256 \
    42894ceb3cfce1fefa4a72bde91385321fee3ecd1712e6a6fb5330560f132a81 \
  --scene-policy \
    src/data/policies/stage_b_three_class_scene_groups_v1.json \
  --scene-policy-sha256 \
    8af1c5269a2615cc7782f04986d7c0a81216cb01892470f34c95fb3c949148ac \
  --project-config config.yaml \
  --project-config-sha256 \
    c8aefdc903d6d6aa965722f32ff3767b0f5e97642ac57467f6233c55a0c000a0 \
  --output-dir data/stage_b_three_class_v1
```

The constructor re-hashes every evidence input, validates every selected ZIP
member against its frozen SHA-256, builds through a sibling staging directory,
and publishes only after all checks pass. Its output intentionally remains
marked **training ready: NO** until the final ground-truth overlays are reviewed
and the controlled-overfit gate passes.

## 7. Current Progress

| Area | Status |
|---|---|
| YOLOv11-seg integration | Engineering implementation and full weak-label run completed |
| Mask R-CNN integration | Engineering implementation and weak-label training/evaluation completed or in final evaluation |
| MiT-B0–Mask2Former integration | Environment, backbone, model, data loading, overfit, full weak-label training, predictor, and evaluation completed |
| Current dataset mask quality | Failed final Stage-B acceptance |
| R1 mask audit | Completed on HPC: 3,466 images and 8,428 annotations; 2,599 exact rectangles, 770 near rectangles, and 131 invalid polygons |
| R2 provenance | All 3,466 images and 8,428 annotations resolved; formal gate still blocked by incomplete source version/licence metadata |
| R3 initial dry run | Completed: 2,074 Kaggle annotations rejected and 6,354 annotations quarantined |
| RDD review | 36 class-stratified previews reviewed; RDD Pothole and Alligator Crack rejected at source/class level; Patch remains quarantined |
| RDD decision | Completed on HPC: 4,083 rejected, 4,345 quarantined, and 2,009 RDD annotations newly rejected; evidence archive preserved |
| Pothole-Mix selected archive | Downloaded and SHA-verified; 1,016 recoverable pairs across four classes, including 36 deterministic Pothole aliases |
| Pothole-Mix raw-mask audit | Completed on HPC and reviewed: integrity passed, but instance/class correctness remains unaccepted |
| Final taxonomy scope | Frozen to Alligator Crack, Longitudinal Crack, and Transverse Crack; Pothole, Manhole, and Patch removed |
| Taxonomy decision recorder | Completed on HPC: 5,155 rejected, 3,273 quarantined, and 1,072 newly changed to rejected |
| Pothole-Mix conversion comparison | Completed on HPC and reviewed for all 391 crack pairs; seven-pixel proxy conversion accepted |
| Pothole-Mix conversion policy | Completed: 386 candidates, five over-capacity Alligator pairs quarantined, and 51 dropped-pixel flags preserved |
| Colab remediation handoff | Restored and SHA-verified from evidence archive `e6864595...a63719` |
| Original Pothole-Mix source | Downloaded in Colab and structurally verified; exact archive identity frozen as `7b95ff42...8d74e` |
| Pothole-Mix source/split provenance | Passed in Colab: 386/386 candidates resolved uniquely, with zero ambiguous or unresolved records |
| Candidate split feasibility | Completed: zero exact duplicate groups and three visually confirmed same-scene pairs frozen into leakage-safe groups |
| Final Stage-B constructor | Implemented and locally verified; Colab execution against the 386-candidate evidence chain is pending |
| Final Stage-B construction/retraining | Construction can now run; final overlays and controlled overfit still gate fresh full retraining |
| Final scientific model comparison | Blocked |
| Next gate | Construct `data/stage_b_three_class_v1`, review its final ground-truth overlays, then run controlled overfit |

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
