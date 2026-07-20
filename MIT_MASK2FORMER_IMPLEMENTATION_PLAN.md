# MiT-Mask2Former Instance Segmentation Implementation Plan

## Document Status

- Status: ready for incremental engineering implementation; scientific
  training and comparison remain gated on verified instance masks
- Scope: add a third experimental instance-segmentation model without replacing
  the existing YOLO11-seg or Mask R-CNN baselines
- Proposed model name: `MiT-Mask2Former`
- Primary framework: MMDetection 3.3.0
- Backbone source: SegFormer's Mix Vision Transformer (MiT-B0 first, MiT-B1
  only after the promotion gate)
- Instance architecture: official MMDetection Mask2Former pixel decoder,
  masked-query decoder, matching, losses, and postprocessing
- Proposed controlled contribution: class-conditional soft-clDice on matched
  crack-instance masks, disabled in the baseline
- Compute target: one NVIDIA L4 GPU with approximately 23 GB VRAM
- Team: Jia Le, Lui Qiu Yang, Irene Goh, and Boon Ong
- Execution authorization: implementation may begin without lecturer approval.
  Any later lecturer feedback is advisory unless the team explicitly changes
  the project scope.
- Dataset sequence: use the current CP1 dataset first for bounded architecture,
  plumbing, overfit, and runtime validation; replace it with a separately
  verified instance-segmentation dataset before scientific training or claims.
- Execution decision (2026-07-20): acquisition and verification of the Stage B
  dataset are deferred. Continue E1 and bounded E2 engineering with the current
  CP1 dataset only; Phase 4, full-baseline training, ablations, and scientific
  comparison remain blocked until the Stage B quality gate is revisited.

This document is implementation guidance. It does not modify the locked Day-0
contracts, rewrite completed Track A-D results, or claim that the proposed model
will outperform the existing baselines.

---

## 1. Capability Statement

After this work, the project will have a reproducible third model that:

1. Accepts an RGB road image.
2. Uses a SegFormer MiT-B0 or MiT-B1 backbone to extract four-scale features.
3. Uses Mask2Former to predict separate road-damage instance masks, classes,
   confidence scores, and mask-derived boxes.
4. Returns the existing `list[DetectionResult]` predictor contract.
5. Can be evaluated beside YOLO11-seg and Mask R-CNN under the same held-out
   COCO instance-segmentation protocol.
6. Supports one isolated crack-specific loss contribution whose effect is
   measured through a controlled ablation.

The final system must describe this architecture accurately:

> MiT-Mask2Former retains SegFormer's hierarchical MiT encoder and replaces the
> original semantic MLP decoder with Mask2Former's multi-scale pixel decoder and
> masked-query instance decoder.

It must not be described as Mask2Former being a type of SegFormer, or as the
original SegFormer directly producing instances.

---

## 2. Fixed Constraints And Invariants

### 2.1 Existing project contracts

The following remain unchanged:

- `config.yaml` is the project-level source of truth.
- Class IDs and names must be explicit and reproducible.
- Every predictor exposes `predict_frame(frame_bgr)`.
- Every prediction is a `DetectionResult` with an `(H, W)` binary mask matching
  the original frame, `bbox`, `class_id`, `class_name`, `confidence`,
  `mask_area`, and `severity={}`.
- Track D remains responsible for severity, geotagging, matching, reporting,
  API, and dashboard behavior.
- Train, validation, and test images remain disjoint.
- Validation data is used for architecture choice, learning-rate choice,
  threshold choice, and loss-weight choice.
- The test split is evaluated once after the experiment is frozen.
- Large datasets, model weights, logs, and rendered galleries stay out of Git.

### 2.2 Scientific constraints

- YOLO11-seg and Mask R-CNN remain baselines. Their completed runs must not be
  deleted or retroactively re-labelled as failed because a new model is added.
- The plain MiT-Mask2Former baseline must be trained and evaluated before the
  crack-specific contribution is enabled.
- Only one crack-specific architectural/training contribution is allowed in the
  controlled experiment.
- Negative or null results are valid. The contribution is retained only if the
  pre-declared validation criteria are met.
- No architecture can compensate for rectangular or semantically invalid
  ground-truth masks. The current CP1 labels may be used to test whether the
  implementation builds, trains, resumes, predicts, and can fit supplied
  targets, but they cannot validate real contour quality or comparative model
  performance.
- Corrected and verified instance masks are a blocking gate for the full
  baseline, topology ablation, final comparison, and test claims, not for the
  initial engineering implementation.
- GitHub stars, download count, or a Roboflow page alone do not verify a
  dataset. Provenance, licence, annotation method, and visual mask quality must
  be documented.

### 2.3 Framework constraints

- Use the MMDetection 3.3.0 Mask2Former implementation rather than
  reimplementing its transformer decoder, Hungarian matching, point sampling,
  or instance postprocessing.
- Treat MMSegmentation only as the source of the MiT backbone implementation and
  pretrained MiT weights. MMDetection remains the runner and instance framework.
- Do not use MMSegmentation's semantic `EncoderDecoder` wrapper for the final
  instance model.
- Do not fork or edit installed MMDetection package files. Project extensions
  must be registered from this repository through `custom_imports`.
- Full MMCV with compiled operators is required. `mmcv-lite` is insufficient
  for the multi-scale deformable-attention pixel decoder.

---

## 3. Explicit Non-Goals

This lane does not:

- replace YOLO11-seg or Mask R-CNN before a fair evaluation;
- redesign the dashboard, GPS pipeline, severity formula, or GeoJSON schema;
- create a completely original transformer decoder;
- add center heatmaps, offset regression, skeleton anchors, watershed grouping,
  or connected-component instance creation;
- use semantic-only masks as instance ground truth without a documented and
  human-reviewed conversion policy;
- tune any hyperparameter on the held-out test split;
- commit datasets, checkpoints, API keys, `.env`, HPC logs, or generated images;
- promise 30 FPS or a target AP before measurement on the NVIDIA L4;
- claim the soft-clDice algorithm itself as an original invention.

---

## 4. Locked Baseline Architecture

### 4.1 Data flow

```text
RGB image
  -> MMDetection DetDataPreprocessor
  -> MiT-B0 backbone (MiT-B1 only after promotion)
       F1: stride 4
       F2: stride 8
       F3: stride 16
       F4: stride 32
  -> Mask2Former MSDeformAttn pixel decoder
       transformer features at strides 8, 16, 32
       per-pixel mask embedding at stride 4
  -> Mask2Former masked transformer decoder
       100 learnable queries by default
       class logits including no-object
       one mask logit map per query
  -> MMDetection instance postprocessor
       class score x mean foreground mask score
       full-resolution binary mask
       box derived from mask
  -> MiTMask2FormerPredictor
  -> list[DetectionResult]
```

### 4.2 Backbone variants

The implementation starts with MiT-B0.

| Variant | Output channels | Intended role |
|---|---|---|
| MiT-B0 | `[32, 64, 160, 256]` | Required baseline, environment and memory validation |
| MiT-B1 | `[64, 128, 320, 512]` | Optional capacity increase after B0 is stable |

Both variants must return four tensors at strides `[4, 8, 16, 32]`.

MiT-B1 is promoted only when all conditions hold:

1. MiT-B0 completes the overfit and full-baseline gates.
2. MiT-B1 fits the L4 with AMP and the selected image size without OOM.
3. MiT-B1 improves validation mask AP50:95 by at least `0.01`, or materially
   improves crack-class topology without violating the operational budget.
4. The improvement is large enough to justify additional latency and training
   time.

If these conditions are not met, MiT-B0 remains the selected backbone.

### 4.3 Mask2Former baseline configuration

The first executable configuration uses:

- `num_things_classes`: number of verified trainable road-damage classes;
- `num_stuff_classes`: `0`;
- `num_queries`: `100`, subject to the dataset maximum-instance audit;
- pixel decoder: official `MSDeformAttnPixelDecoder`;
- transformer feature levels: `3`;
- transformer decoder layers: `9`;
- feature channels: `256`;
- class loss: official cross entropy with a no-object class;
- mask losses: official sigmoid cross entropy and Dice;
- matching: official Hungarian classification, mask, and Dice costs;
- point sampling: official `12544` point default initially;
- optimizer: AdamW;
- backbone learning-rate multiplier: `0.1`;
- gradient clipping: official Mask2Former value as the initial baseline;
- deterministic seed: `42` where supported;
- AMP: enabled only after the CUDA smoke test proves finite forward and
  backward passes.

The official multi-GPU learning rate must not be copied unchanged onto one GPU.
The initial single-L4 learning rate is a pilot hypothesis, selected through a
bounded validation experiment and then frozen in `config.yaml` and the dumped
MMEngine config.

### 4.4 Pretraining policy

- Required: load official ImageNet-pretrained MiT backbone weights.
- Default: initialize the Mask2Former pixel and query decoders using their
  framework defaults.
- Optional head warm-start from a COCO Mask2Former checkpoint is not part of the
  first baseline because backbone input projections and class logits differ.
- Any future partial checkpoint loading requires an explicit loaded/skipped-key
  report and a separate ablation. It must not be introduced silently.

---

## 5. Provisional Data And Final Dataset Quality Gate

Dataset readiness is split into an engineering gate and a scientific gate. The
engineering gate permits early implementation on the current CP1 dataset. The
scientific gate remains mandatory before a full baseline or reportable
experiment.

### 5.1 Two-stage dataset policy

#### Stage A - current CP1 engineering dataset

The current CP1 dataset is permitted only for:

- dataset-loader and transform integration;
- CPU config construction and CUDA forward/backward smoke tests;
- checkpoint save/resume and predictor-contract verification;
- a fixed 20-50 image overfit experiment;
- one bounded short run to expose memory, numerical, dataloader, and output-shape
  failures.

Its known box-like masks must remain explicitly labelled as provisional. A
decreasing loss, high overfit AP, or irregular-looking prediction on CP1 proves
only that the model can optimize the supplied targets. It does not prove that
the model follows true road-damage contours, improves over the baselines, or
supports mask-derived severity.

Do not use the current CP1 dataset for topology-loss promotion, final model
selection, final test evaluation, or scientific performance claims. Do not
spend a full production training budget on it.
Use only its train/validation data for Stage A checks; its already-inspected
source test data is not a new held-out scientific test.

#### Stage B - verified final instance dataset

Before Phase 4, replace the provisional data with a separately downloaded and
audited instance-segmentation release. UAG v3 or later is a candidate based on
the observed version history, but no version is accepted merely because its
Roboflow preview looks segmented. Candidate versions must be exported into
separate directories and pass the audits below before selection.

Changing from Stage A to Stage B requires new dataset hashes, run IDs, overfit
evidence, and transformed-mask checks. No Stage A metric carries forward as a
Stage B result.

### 5.2 Required final-dataset properties

The verified final dataset must provide:

- a citable original source, authors or institution, and stable URL or DOI;
- a licence permitting academic use and derivative preprocessing;
- image-level provenance and an annotation-method description;
- per-instance class labels and masks in COCO polygon or RLE format;
- unique image and annotation IDs;
- non-empty, in-bounds, finite masks;
- enough visible detail for representative crack widths after resizing;
- a defensible mapping into the project's frozen class schema;
- a split policy that prevents duplicate scenes or near-duplicates crossing
  train, validation, and test.

Semantic-only crack datasets do not satisfy this gate by default. Connected
components may represent disconnected parts of one physical crack or merge
crossing cracks, so automatic component-to-instance conversion is not accepted
as ground truth without a written policy and human verification.

### 5.3 Required audits

Produce a machine-readable and human-reviewable report containing:

- source, licence, citation, checksum, image count, and annotation count;
- class distribution by split;
- images with zero instances;
- maximum and percentile instances per image;
- mask area and box area distributions;
- exact-rectangle rate;
- polygon vertex-count distribution;
- invalid, empty, clipped, self-intersecting, and out-of-frame polygons;
- rasterized mask width/area after the proposed training resize;
- duplicate and near-duplicate leakage checks;
- at least 25 ground-truth overlays per common class and all available examples
  for rare classes;
- an explicit human-review conclusion about whether masks follow visible road
  damage.

### 5.4 Class-support decision

For every configured class, record one of:

- trainable: sufficient verified training instances exist;
- retained but limitation-only: evaluated descriptively, with no claim that the
  model can learn it;
- merged: supported by the dataset ontology and a documented team decision;
- removed: excluded from this experiment with report justification.

A class with zero training instances cannot be presented as a learned class.
The current `D0w0` gap must be resolved or disclosed before model construction.

### 5.5 Data freeze artifact

Before full training, create an ignored HPC manifest and a tracked summary with:

- dataset version and source URLs;
- SHA-256 of each COCO annotation file;
- class mapping;
- split image IDs and counts;
- duplicate-check settings;
- review date and reviewers;
- chosen training image size and the evidence for it.

No model run is comparable if this manifest changes.

---

## 6. Environment And HPC Resource Plan

### 6.1 Working locations

- Local Windows checkout: code, unit tests, documentation, review, and Git.
- HPC CPU session: dataset audits, JSON validation, gallery generation, and
  lightweight preprocessing.
- HPC full NVIDIA L4 session or scheduled job: CUDA smoke tests, training,
  validation, test inference, and FPS/VRAM measurement.

Do not edit the same uncommitted file independently on local and HPC. Push a
reviewed feature-branch commit from one environment and pull that exact commit
in the other environment.

### 6.2 Environment compatibility gate

Start from the known working Track C MMDetection environment and record:

```text
Python
PyTorch and CUDA build
torchvision
MMCV and MMCV compiler/CUDA compiler
MMEngine
MMDetection
MMSegmentation
GPU model and driver
```

Target compatibility range:

- Python 3.11;
- existing PyTorch/CUDA pair only if MMCV operators are compiled for it;
- MMDetection `3.3.0`;
- MMEngine `>=0.7.1,<1.0.0` (project currently pins `0.10.4`);
- full MMCV `>=2.0.0,<2.2.0`;
- MMSegmentation `1.2.2` as the MiT source, after import compatibility passes.

Required smoke checks:

1. `import torch, mmcv, mmcv.ops, mmengine, mmdet, mmseg` succeeds.
2. CUDA is available and reports NVIDIA L4.
3. `MultiScaleDeformableAttention` performs one CUDA forward and backward pass.
4. MiT-B0 produces the four expected feature shapes.
5. The complete 10-class Mask2Former config builds.
6. One synthetic batch produces finite losses and finite gradients.

Do not launch training if any compiled-op check fails.

### 6.3 L4 operating envelope

Initial resource settings:

- one full NVIDIA L4, not a fractional GPU;
- batch size `1` or `2`, selected by measurement;
- gradient accumulation to reach a documented effective batch size;
- AMP after finite-loss verification;
- MiT `with_cp=True` only if required by memory profiling;
- fixed-shape crops for stable memory use;
- checkpoint every validation interval plus `best` and `last`;
- persistent scheduler job preferred over `nohup` in an ephemeral interactive
  allocation;
- job ID, PID where applicable, log path, run directory, and git commit stored
  in the run manifest.

Profile `640`, then `768` only if thin-mask retention or validation evidence
justifies the extra cost. Do not move to `1024` before a measured L4 profile.

---

## 7. Proposed Repository Layout

```text
config.yaml
configs/
  mit_mask2former/
    mit_b0_mask2former_road_damage.py
    mit_b1_mask2former_road_damage.py
src/
  models/
    mit_mask2former/
      __init__.py
      backbone.py
      topology_loss.py
      topology_head.py
      predictor.py
      trainer.py
      training_cli.py
      spot_check.py
scripts/
  check_mit_mask2former_env.py
  check_instance_dataset.py
  check_mit_mask2former_run.py
  run_training_mit_mask2former.sh
  run_mit_mask2former_eval.sh
  mit_mask2former_status.py
tests/
  test_mit_backbone.py
  test_mit_mask2former_config.py
  test_mit_mask2former_predictor.py
  test_mit_mask2former_trainer.py
  test_mit_mask2former_cli.py
  test_mit_mask2former_run_check.py
  test_topology_loss.py
  test_mit_mask2former_spot_check.py
outputs/
  reports/
  mit_mask2former_spot_check/
runs/
  mit_mask2former/
```

Generated data, logs, galleries, run directories, and checkpoints must remain
ignored. Only source, tests, small fixtures, configs, and concise result
summaries belong in Git.

---

## 8. Ownership And Merge Boundaries

| Member | Primary ownership | Must not edit without owner coordination |
|---|---|---|
| Jia Le | Stage A/Stage B dataset records, quality checker, manifests, and verified split handoff | model heads and predictor |
| Lui Qiu Yang | environment checker, MiT adapter, MMDetection configs, trainer, CLI, HPC launch/run checker | evaluation formulas and topology-loss implementation |
| Irene Goh | official Mask2Former reference validation, topology loss/head, predictor, visual spot-check | dataset split generation and global evaluation policy |
| Boon Ong | common evaluator/comparator extension, metrics, latency/VRAM profiling, integration and report tables | model training internals and source annotation changes |

Shared files use one temporary owner per phase:

- `config.yaml`: Lui during model implementation, then Boon during final
  threshold freeze; never edited concurrently.
- `requirements.txt`: Lui only, after the environment gate.
- `src/pipeline/schemas.py`: no schema change expected; Boon reviews contract
  compatibility.
- integration/evaluation modules: Boon owns; other members contribute through
  tests or agreed interfaces.

Recommended implementation branch after the current Track B/C work is safely
preserved: `feature/mit-mask2former-instance`. Create it from the agreed team
integration branch, not from an unmerged experimental checkout.

---

## 9. Phase-By-Phase Execution

Existing project checkpoints remain named CP1-CP5. This plan uses `M2F-CP0`
through `M2F-CP7` to avoid changing their historical meaning.

### Phase 0 - Architecture And Evidence-Scope Freeze

Goal: freeze an accurate hybrid description and the boundary between provisional
engineering evidence and later scientific evidence before coding the model.

| Member | Tasks |
|---|---|
| Jia Le | record the current CP1 limitations and hashes; identify UAG v3+ as a candidate family for later version-by-version audit without replacing CP1 yet |
| Lui | write the architecture decision record and exact nomenclature; confirm MiT-B0-first, Mask2Former-as-instance-stack scope, and the Stage A/Stage B evidence boundary |
| Irene | verify official MMDetection Mask2Former components required by the hybrid and identify version/API boundaries |
| Boon | freeze the comparison protocol, validation/test separation, metrics, and how the third model appears beside existing baselines |

Exit gate `M2F-CP0`:

- the team freezes the hybrid description and expected contribution; lecturer
  approval is not an implementation gate;
- the current CP1 path is frozen and labelled engineering-only;
- the requirement to replace CP1 with verified instance masks before Phase 4 is
  recorded;
- semantic-only or box-derived labels are not misrepresented as contour-quality
  ground truth;
- the ten-class schema is accepted, revised, or explicitly limited;
- no implementation ambiguity remains about whether this is a hybrid.

### Phase 1 - Engineering Data And Environment Readiness

Goal: snapshot the provisional inputs and establish a reproducible OpenMMLab
environment without claiming that CP1 is scientifically valid.

| Member | Tasks |
|---|---|
| Jia Le | preserve the existing CP1 audit/gallery, add an engineering-data manifest, and document the known box-like-mask limitation |
| Lui | reproduce the Track C environment, add the environment checker, verify MMCV CUDA ops, and record exact package versions |
| Irene | run an untouched official MMDetection Mask2Former config on a tiny COCO-compatible fixture to prove the framework installation |
| Boon | prepare evaluator fixtures and confirm the supplied COCO masks rasterize identically in MMDetection and the project evaluator |

Exit gate `M2F-CP1`:

- the current CP1 hashes and split IDs are frozen for engineering runs;
- the audit limitation is attached to every Stage A run manifest;
- the full CUDA operator smoke test passes on L4;
- official Mask2Former builds and processes a tiny fixture;
- maximum instances per image is below the selected query capacity.

### Phase 2 - Plain Hybrid Baseline Plumbing

Goal: construct MiT-Mask2Former with no crack-specific contribution.

| Member | Tasks |
|---|---|
| Jia Le | provide a deterministic 20-50 image engineering subset containing dominant box-like targets, available irregular candidates, common/rare classes, potholes, and fixture negatives |
| Lui | implement the registered MiT adapter, B0 config, trainer, CLI, environment status, and configuration dump |
| Irene | implement the `DetectionResult` predictor and spot-check renderer using official MMDetection instance outputs |
| Boon | add evaluator support for the third predictor without altering metric definitions or the original YOLO/Mask R-CNN rows |

Required tests are written before implementation for each owned module.

Exit gate `M2F-CP2`:

- MiT-B0 output channels and strides are asserted;
- `num_things_classes` and class metadata match the active engineering dataset;
- topology-loss weight is exactly `0.0` or the topology head is absent;
- a CPU config-build test passes;
- a GPU forward/backward step has finite losses and gradients;
- predictor masks match original frame size on square and non-square images;
- empty predictions return an empty list, not an exception.

### Phase 3 - Overfit And Resume Proof

Goal: catch architecture, target, label, and checkpoint errors before a full
run.

| Member | Tasks |
|---|---|
| Jia Le | inspect transformed masks from the overfit subset and confirm thin instances are not erased by resize/crop augmentation |
| Lui | train MiT-B0 on the fixed overfit subset with heavy augmentation disabled; stop and diagnose non-finite losses |
| Irene | render ground truth beside predictions at multiple epochs and classify merge, split, class, boundary, and false-positive failures |
| Boon | run COCO mask evaluation, contract checks, latency/VRAM measurement, and a checkpoint resume test |

Exit gate `M2F-CP3`:

- loss decreases and remains finite;
- the model reaches at least `0.80` mask AP50 on the intentionally tiny overfit
  set, or the team documents why this threshold is inappropriate and freezes a
  revised internal engineering threshold;
- masks visibly fit the supplied overfit ground truth; rectangular outputs are
  expected where CP1 targets are rectangular and are not accepted as evidence
  of real contour quality;
- training resumes from `last` without resetting epoch/iteration or optimizer
  state;
- peak VRAM is recorded with at least 10% headroom;
- at most one bounded short CP1 run is used for stability and output-behaviour
  inspection; no full scientific training budget is spent on CP1;
- no full-dataset run starts if overfitting fails.

### Phase 4 - Full Plain Baseline

Goal: replace CP1 with verified instance masks, repeat the dataset-dependent
proofs, then train and evaluate the unmodified MiT-Mask2Former baseline.

Phase 4 cannot start from the current box-like CP1 labels. First select and
freeze a Stage B dataset using Section 5. After the switch, rerun the 20-50 image
overfit, transformed-mask audit, query-capacity check, leakage check, and
predictor gallery before launching the full run.

| Member | Tasks |
|---|---|
| Jia Le | verify the selected Stage B masks and run references the new frozen data manifest; monitor dataloader/mask warnings |
| Lui | launch and monitor MiT-B0 training as a persistent HPC job; preserve config, environment, logs, best/last checkpoints, and run manifest |
| Irene | perform scheduled validation spot-checks without changing the test threshold or hiding failure cases |
| Boon | collect validation COCO metrics, per-class results, topology diagnostics, FPS, latency, and VRAM; do not touch the test split |

MiT-B1 may begin only after MiT-B0 completes this phase and passes the promotion
conditions in Section 4.2.

Exit gate `M2F-CP4`:

- verified train/validation/test instance masks pass machine checks and human
  review;
- the new Stage B hashes and split IDs are frozen and differ clearly from Stage
  A run manifests;
- the repeated Stage B overfit and transformed-mask checks pass;
- the selected baseline run finishes or stops for a documented scheduler rule;
- all loss values are finite;
- best-checkpoint selection uses validation `coco/segm_mAP` explicitly;
- a deterministic validation report and visual gallery exist;
- no threshold or hyperparameter has been selected from test results;
- the plain baseline row is frozen before contribution work begins.

### Phase 5 - One Controlled Crack-Specific Contribution

Goal: add class-conditional soft-clDice without changing the dataset, backbone,
decoder, augmentation, schedule, or evaluation protocol.

| Member | Tasks |
|---|---|
| Jia Le | confirm which verified classes are genuinely thin/network-like and review topology-target masks for those classes |
| Lui | expose contribution settings in `config.yaml` and the generated MMDetection config; keep launcher/run manifests identical except declared fields |
| Irene | implement and unit-test soft-clDice and the custom Mask2Former head that applies it to matched final-layer crack masks only |
| Boon | pre-register the ablation table, topology metrics, promotion rule, and statistical/repeated-run limitations |

Initial topology class candidates are:

```text
D00, D01, D0w0, D10, D11, D20
```

This list is not final until Phase 4 freezes the verified Stage B ontology and
label quality.
`D40`, `D43`, `D44`, and `D50` do not receive topology loss by default.

Contribution implementation rules:

- subclass the MMDetection 3.3.0 Mask2Former head in the project registry;
- do not modify the installed package;
- retain all official class, BCE, Dice, matching, and auxiliary losses;
- compute topology loss only for positively matched final-decoder masks whose
  ground-truth class is in `topology_classes`;
- use differentiable PyTorch soft-skeleton operations only;
- ensure empty masks, no positive matches, and batches without crack classes
  produce finite zero contribution;
- use `topology_loss_weight: 0.0` to reproduce the plain baseline code path;
- test a small validation-only weight grid, then freeze one value;
- do not add a second boundary, focal, center, offset, or skeleton branch.

Exit gate `M2F-CP5`:

- perfect masks have lower topology loss than deliberately broken masks;
- non-topology classes receive no topology contribution;
- zero-positive batches remain finite;
- baseline mode reproduces baseline losses within deterministic tolerance;
- one contribution weight is selected using validation only;
- every changed experimental variable is recorded.

### Phase 6 - Controlled Ablation Training

Goal: compare the plain baseline against the single-contribution model fairly.

| Member | Tasks |
|---|---|
| Jia Le | verify both runs use identical data hashes and split IDs |
| Lui | launch the selected contribution run using the same backbone, initialization policy, image size, effective batch, optimizer, and schedule |
| Irene | produce paired visual comparisons using the same validation image manifest |
| Boon | calculate the frozen validation metrics and apply the contribution promotion rule |

Promotion rule:

The contribution is promoted only if it improves the pre-declared crack-class
topology metric and does not reduce overall validation mask AP50:95 by more than
`0.01`, produce a material false-positive increase, or make runtime unsuitable
for the intended role. Otherwise, retain plain MiT-Mask2Former and report the
contribution as a negative ablation.

Exit gate `M2F-CP6`:

- exactly one final hybrid variant is selected;
- the selection is based only on validation evidence;
- qualitative results use the same image manifest and visualization settings;
- failed or non-promoted runs remain archived and labelled accurately;
- model/config/checkpoint hashes are frozen for final test.

### Phase 7 - Final Test, Comparison, And Optional Integration

Goal: evaluate once on held-out test data and decide whether the hybrid is a
research-only result or an operational candidate.

| Member | Tasks |
|---|---|
| Jia Le | verify test image IDs and test annotation hash match the frozen manifest |
| Lui | run final checkpoint inference once and archive the exact command, config, log, and timing environment |
| Irene | complete the final blinded spot-check gallery and error taxonomy |
| Boon | produce the consolidated comparison table and, only after a separate documented team decision, wire the predictor into the selectable pipeline |

The consolidated table contains:

1. Traditional CV baseline.
2. Existing YOLO11-seg result.
3. Existing Mask R-CNN result.
4. Plain MiT-Mask2Former validation ablation result.
5. Selected final MiT-Mask2Former test result.

Do not silently rewrite the existing two-model selection rule. Initially, the
hybrid is an additional research row. It becomes a deployment candidate only if:

- its `DetectionResult` contract and end-to-end smoke test pass;
- the team records an explicit updated multi-model selection policy;
- its measured batch-one FPS/latency meets the intended operational role;
- dashboard and pipeline changes are separately reviewed.

Exit gate `M2F-CP7`:

- final test metrics and per-class limitations are recorded once;
- B5-style visual acceptance uses actual ground truth and predictions;
- clean-road negatives are represented;
- report wording distinguishes architecture evidence from inference;
- model artefacts are backed up outside Git with hashes;
- research-only versus deployed status is explicit.

---

## 10. Training And Experiment Protocol

### 10.1 Required run sequence

```text
E0: official MMDetection Mask2Former fixture smoke
E1: MiT-B0 synthetic forward/backward smoke
E2: MiT-B0 current-CP1 20-50 image overfit plus one bounded engineering run
E3: MiT-B0 verified-dataset 20-50 image overfit and transformed-mask proof
E4: MiT-B0 full plain baseline, with optional MiT-B1 profile and promotion
E5: selected plain baseline with topology weight 0.0 verification
E6: selected backbone plus class-conditional soft-clDice
E7: final selected model on held-out test, once
```

### 10.2 Controlled variables

Between E5 and E6, hold constant:

- dataset manifest and split;
- pretrained backbone checkpoint;
- random seed policy;
- backbone variant;
- image size and augmentations;
- batch size and gradient accumulation;
- optimizer, scheduler, warmup, clipping, and total training length;
- Mask2Former queries, decoder, matching, and standard loss weights;
- checkpoint-selection metric;
- validation image manifest and evaluation code.

The only intended difference is `topology_loss_weight` and the enabled custom
head required to calculate it.

### 10.3 Learning-rate selection

Because the official Mask2Former recipe uses effective batch size 16 across
eight GPUs and does not define a guaranteed AdamW scaling rule for one GPU:

1. measure the largest stable physical batch on L4;
2. choose a documented effective batch using gradient accumulation;
3. test at most three conservative learning rates on the overfit/validation
   path;
4. reject any setting with non-finite loss or unstable gradients;
5. freeze the selected value before full baseline training;
6. reuse it unchanged for the controlled contribution run.

### 10.4 Threshold policy

- Mask binarization follows the framework baseline initially.
- Instance score threshold is selected on validation data.
- A small, pre-declared threshold sweep may be used for operational P/R/F1.
- COCO AP is reported from ranked predictions, not replaced by one operating
  threshold.
- The selected threshold is written to config before final test.
- Test previews must not be used to choose a cleaner-looking threshold.

---

## 11. Evaluation Contract

### 11.1 Primary metrics

- COCO mask AP50:95;
- COCO mask AP50;
- per-class mask AP;
- AP for small, medium, and large masks when defined.

### 11.2 Operational and diagnostic metrics

- precision, recall, and F1 at the locked validation-selected threshold;
- mean IoU over one-to-one, same-class matched masks at IoU `0.50`;
- false positives per negative image;
- boundary IoU or boundary F-score;
- crack-class clDice/topology score, reported separately from COCO AP;
- batch-one GPU FPS after warmup;
- median and P95 inference latency;
- peak allocated VRAM;
- model parameters and checkpoint size;
- per-class support and failure examples.

### 11.3 Qualitative acceptance

Use a fixed manifest containing:

- thin longitudinal and transverse cracks;
- branching/alligator cracking;
- irregular potholes;
- road markings, shadows, repairs, wet surfaces, vehicles, and clean roads;
- small distant defects;
- common and rare classes.

Each preview shows:

- original image;
- ground-truth mask and class;
- predicted mask, box, class, and confidence;
- matched IoU and match status where ground truth exists;
- no box-filled substitute for a mask;
- no cherry-picked replacement of difficult images.

### 11.4 Interpretation rule

The final report must separate:

- evidence from published SegFormer, Mask2Former, and soft-clDice work;
- implementation facts verified in this repository;
- measured results on the verified road-damage dataset;
- project-specific inference or limitations.

No COCO benchmark number from a paper is an expected target for this dataset.

---

## 12. Test-Driven Verification Plan

New functional code follows red, green, refactor. New project-owned Python
modules target at least 80% line coverage, excluding external OpenMMLab code,
generated configs, and actual GPU training time.

### 12.1 Unit tests

| Test | Required assertions |
|---|---|
| MiT adapter | B0/B1 channels and strides; valid registration; pretrained-key loading report |
| Config | ten or verified class count; zero stuff classes; 100 queries; correct in-channels; contribution disabled by default |
| Dataset checker | rejects empty/invalid masks, duplicate split IDs, missing files, and unsupported annotation types |
| Topology loss | finite on empty inputs; perfect lower than broken; differentiable; class gate works |
| Predictor | original `(H,W)` mask; box encloses mask; valid score/class; empty output safe; `severity={}` |
| Run checker | rejects missing best/config/log, NaN/Inf losses, wrong dataset hash, or incomplete manifest |
| Spot check | deterministic sample manifest; positive and negative coverage; summary JSON schema |

### 12.2 Integration tests

- build the complete MMDetection model from repository config;
- load one COCO batch and calculate all standard losses;
- perform one CUDA optimizer step with finite gradients;
- save, resume, and continue a checkpoint;
- run predictor output through Track D matching without an adapter change;
- encode predicted masks to COCO RLE and evaluate a tiny fixture;
- run topology weight `0.0` and verify no topology loss affects optimization;
- run the common evaluator on YOLO, Mask R-CNN, and MiT-Mask2Former predictor
  interfaces using fabricated or stub outputs.

### 12.3 HPC acceptance checks

- `nvidia-smi` and PyTorch identify the same L4;
- MMCV deformable-attention CUDA op runs forward/backward;
- peak VRAM leaves at least 10% headroom;
- a killed/restarted job resumes correctly;
- logs update without buffering;
- `best` and `last` checkpoints are distinct and readable;
- final run checker reports the dataset, config, environment, and git hashes.

### 12.4 Final verification commands

Exact commands will be implemented with the scripts, but the final sequence is:

```bash
python scripts/check_instance_dataset.py --config <verified-config>
python scripts/check_mit_mask2former_env.py
python -m pytest tests/test_mit_backbone.py tests/test_mit_mask2former_config.py -q
python -m pytest tests/test_topology_loss.py tests/test_mit_mask2former_predictor.py -q
bash scripts/run_training_mit_mask2former.sh --mode overfit --device 0
python scripts/check_mit_mask2former_run.py --run <overfit-run>
bash scripts/run_training_mit_mask2former.sh --mode real --device 0
python scripts/check_mit_mask2former_run.py --run <real-run>
bash scripts/run_mit_mask2former_eval.sh --checkpoint <selected-best>
python -m pytest -q
```

---

## 13. Run Artifacts And Reproducibility

Every run directory must contain or reference:

- run ID and human-readable experiment name;
- git commit and branch;
- dataset-manifest and annotation hashes;
- fully resolved MMEngine config;
- project `config.yaml` snapshot;
- environment report and `pip freeze`;
- random-seed settings;
- launcher command, scheduler job ID, hostname, GPU, and start/end time;
- train/validation logs;
- best and last checkpoints;
- finite-loss/run-check summary;
- validation metrics and per-class metrics;
- fixed-manifest visual spot-check summary;
- latency, FPS, and VRAM report;
- failure status and reason when rejected.

Minimum tracked result summary:

```json
{
  "model": "mit-b0-mask2former",
  "variant": "baseline-or-topology",
  "git_commit": "...",
  "dataset_manifest_sha256": "...",
  "checkpoint_sha256": "...",
  "validation_threshold": null,
  "mask_mAP_50_95": null,
  "mask_mAP_50": null,
  "crack_cldice": null,
  "fps_batch1": null,
  "latency_p95_ms": null,
  "peak_vram_mb": null
}
```

Use real measured values only. Missing metrics remain explicit nulls, not zeros
that could be mistaken for model performance.

---

## 14. Risks, Stop Gates, And Recovery

| Risk | Early signal | Required response |
|---|---|---|
| Later lecturer feedback disputes the hybrid framing | report/methodology review raises naming or novelty concerns | preserve the engineering implementation, describe the architecture accurately, and revise the research framing before submission; this does not retroactively block Phases 1-3 |
| Provisional dataset is semantic-only or box-derived | audit/galleries show no trustworthy instances | continue only bounded Stage A engineering checks; acquire a verified release before Phase 4 and do not train or report a final model on the provisional labels |
| Rare/empty classes | zero or negligible train support | merge/remove/add data through a documented team decision, or disclose as non-learnable |
| MMCV CUDA mismatch | `mmcv.ops` import or backward fails | rebuild a clean pinned environment; do not patch around compiled-op failure |
| MiT registry incompatibility | MMDetection cannot build backbone | use a thin project-registered adapter; if necessary vendor the official Apache-licensed MiT implementation with attribution |
| Full model cannot overfit tiny set | AP/loss gate fails | inspect labels, transforms, class mapping, matching, and mask resolution; prohibit full run |
| NaN/Inf loss | run checker or log detects non-finite value | stop run; inspect labels, AMP, LR, clipping, and operator compatibility before retry |
| L4 OOM | less than required headroom or allocation failure | reduce physical batch, use accumulation/AMP/checkpointing, then profile image size; do not change many variables together |
| Thin masks disappear at stride 4 | transformed-mask audit shows empty/narrow targets | increase justified resolution or revise augmentations before training |
| Query ceiling too low | max instances approaches query count | increase queries based on audit and re-profile memory |
| Contribution harms AP or false positives | M2F-CP6 promotion fails | retain plain baseline and report negative ablation |
| Model misses 30 FPS | batch-one profile fails operational gate | retain as research model; keep YOLO as deployment candidate |
| Test leakage | any test-driven decision is discovered | invalidate affected result and rerun from the last clean validation-only decision point |

The same blocking condition should not trigger repeated full training attempts.
Each retry changes one diagnosed variable and receives a new run ID.

---

## 15. Estimated Effort And Calendar

Phases 0-3 can begin with the current provisional CP1 dataset. Phase 4 onward
depends on a verified instance dataset and its frozen manifest.

| Phase | Person-days | Likely elapsed time |
|---|---:|---:|
| Phase 0: architecture/evidence-scope freeze | 2-4 | 2-4 days |
| Phase 1: data/environment readiness | 7-12 | 1-2 weeks |
| Phase 2: baseline plumbing | 8-13 | 1.5-2.5 weeks |
| Phase 3: overfit/resume proof | 4-7 | 0.5-1.5 weeks |
| Phase 4: full baseline and B0/B1 gate | 6-10 | 1-2 weeks plus queue time |
| Phase 5: topology contribution | 7-12 | 1.5-2.5 weeks |
| Phase 6: controlled ablation | 4-7 | 1-2 weeks plus queue time |
| Phase 7: final test/integration/report | 5-8 | 1-2 weeks |
| Total | 43-73 | approximately 7.5-12.5 calendar weeks |

Dataset acquisition or manual instance annotation is excluded and may dominate
the schedule. Reimplementing Mask2Former instead of using MMDetection is also
excluded and is not approved by this plan.

---

## 16. Final Acceptance Checklist

### Methodology

- [ ] The team froze the name, hybrid architecture, evidence boundaries, and one
  contribution; lecturer approval was not treated as an implementation gate.
- [ ] Report does not call Mask2Former a SegFormer.
- [ ] Report does not claim a completely original decoder.

### Data

- [ ] Source, licence, citation, annotation method, and checksums are recorded.
- [ ] Stage A runs are labelled engineering-only and contain no scientific
  performance claim.
- [ ] Verified Stage B instance masks pass machine and human quality review
  before the full baseline.
- [ ] Train/validation/test leakage check passes.
- [ ] Class-support decisions and rare-class limitations are frozen.

### Environment

- [ ] Exact OpenMMLab environment is recorded.
- [ ] Full MMCV CUDA ops pass on NVIDIA L4.
- [ ] MiT feature and complete Mask2Former forward/backward tests pass.

### Baseline

- [ ] Plain MiT-B0 Mask2Former overfits the provisional controlled subset for
  engineering validation.
- [ ] The overfit and transformed-mask proofs are repeated on Stage B before the
  full baseline.
- [ ] Full plain baseline produces finite losses and valid artefacts.
- [ ] MiT-B1 is either promoted by evidence or explicitly rejected.

### Contribution

- [ ] Only class-conditional soft-clDice differs from the selected baseline.
- [ ] Baseline weight `0.0` is reproducible.
- [ ] Contribution passes or fails the pre-declared promotion rule honestly.

### Evaluation

- [ ] Threshold and model selection use validation only.
- [ ] Final test is run once after model/config/checkpoint freeze.
- [ ] COCO mask AP, per-class AP, P/R/F1, IoU, topology, FPS, latency, and VRAM
  are reported.
- [ ] The same visual manifest is used for paired comparisons.
- [ ] Clean roads and known confounders are included.

### Integration

- [ ] Predictor returns the unchanged `DetectionResult` contract.
- [ ] Existing YOLO and Mask R-CNN results remain reproducible.
- [ ] Existing selection logic is not silently rewritten.
- [ ] Hybrid status is explicitly research-only or selected for deployment by a
  documented team decision.
- [ ] Full unit/integration suite passes with at least 80% coverage on new
  project-owned modules.

---

## 17. Decision Basis And Primary References

- SegFormer paper: <https://arxiv.org/abs/2105.15203>
- Official MMSegmentation MiT backbone:
  <https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/models/backbones/mit.py>
- Official SegFormer head:
  <https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/models/decode_heads/segformer_head.py>
- Mask2Former paper:
  <https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.html>
- MMDetection 3.3.0 instance config:
  <https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/mask2former/mask2former_r50_8xb2-lsj-50e_coco.py>
- MMDetection 3.3.0 Mask2Former head:
  <https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/mask2former_head.py>
- MMDetection 3.3.0 compatibility table:
  <https://mmdetection.readthedocs.io/en/v3.3.0/notes/faq.html>
- MMSegmentation 1.2.2 compatibility table:
  <https://mmsegmentation.readthedocs.io/en/main/notes/faq.html>
- soft-clDice paper:
  <https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html>
