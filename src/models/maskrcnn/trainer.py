"""Mask R-CNN (MMDetection) two-phase training entry points.

Track C, steps C1-C2. Mirrors Track B's structure: config-driven from
``config.yaml``, dependency-injected heavy imports so the plumbing can be
unit-tested without ``mmdet``/``mmengine`` installed, and a stub pass that
confirms both phases execute and checkpoint end-to-end on the 20-image stub
before the real split lands at CP1.

Backend is MMDetection (``mmdet`` + ``mmengine``), per ``config.yaml``
``maskrcnn.backend: mmdetection``. Every locked numeric parameter
(phase iteration budgets/lrs, momentum, weight decay, batch size, ROI sampler
size, NMS and score thresholds, workers, backbone) is read from config and
never hard-coded here.

Duration is locked in ITERATIONS, not epochs: "phase1 (frozen, 5,000 iters)
-> phase2 (unfrozen, 20,000 iters)". config.yaml's ``maskrcnn.phase1_epochs``
/ ``phase2_epochs`` keys (5, 20) carry that exact budget in thousands
(5*1000=5,000, 20*1000=20,000 -- see ``ITERS_PER_LOCKED_EPOCH_UNIT``), so
training here runs MMEngine's ``IterBasedTrainLoop``, not an epoch-based loop.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.models.maskrcnn.mm_config import (
    BASE_CONFIG,
    apply_model_overrides,
    class_names as _class_names,
    load_base_config,
    set_image_scale as _set_image_scale,
)


__all__ = ["BASE_CONFIG", "setup_cfg", "train", "train_phase", "train_stub"]

# COCO-pretrained Mask R-CNN weights used as the phase-1 starting point when
# config.yaml maskrcnn.pretrained is true (transfer learning onto road damage).
PRETRAINED_CHECKPOINT = (
    "https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/"
    "mask_rcnn_r50_fpn_1x_coco/"
    "mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth"
)

# Two-phase transfer-learning schedule. Phase 1 freezes the whole ResNet
# backbone (all 4 stages + stem) and trains only FPN/RPN/ROI heads; phase 2
# unfreezes the backbone for full fine-tuning.
PHASE1_FROZEN_STAGES = 4
PHASE2_FROZEN_STAGES = -1

# The locked report specifies duration in ITERATIONS, not epochs: "phase1
# (frozen, 5,000 iters) -> phase2 (unfrozen, 20,000 iters)". config.yaml's
# maskrcnn.phase1_epochs/phase2_epochs keys (5, 20) encode that same budget in
# thousands of iterations (5*1000=5,000, 20*1000=20,000) so training here uses
# MMEngine's IterBasedTrainLoop with max_iters, not an epoch-based loop.
ITERS_PER_LOCKED_EPOCH_UNIT = 1000

DEFAULT_WORK_DIR = "runs/maskrcnn"

# Filename Track D's CP3 handoff expects for the finished Mask R-CNN weights,
# per the integration checkpoints document.
MODEL_FINAL_FILENAME = "model_final.pth"

# Real split (published into config.yaml paths.data_splits at CP1). COCO layout.
# data_root itself is read from config["paths"]["data_splits"] in train()/
# train_phase() when not passed explicitly — no hardcoded default here.
DEFAULT_TRAIN_ANN = "train/annotations.json"
DEFAULT_TRAIN_PREFIX = "train/images/"
DEFAULT_VAL_ANN = "val/annotations.json"
DEFAULT_VAL_PREFIX = "val/images/"

# Stub layout: a single instances.json over all 20 images, reused for train and
# val. Enough to prove the two-phase loop plumbs together (won't converge).
STUB_DATA_ROOT = "data/stub"
STUB_ANN = "instances.json"
STUB_PREFIX = "images/"
STUB_MAX_ITERS = 20


def setup_cfg(
    config: dict[str, Any],
    *,
    phase: int,
    data_root: str | Path,
    work_dir: str | Path,
    train_ann: str = DEFAULT_TRAIN_ANN,
    train_prefix: str = DEFAULT_TRAIN_PREFIX,
    val_ann: str = DEFAULT_VAL_ANN,
    val_prefix: str = DEFAULT_VAL_PREFIX,
    max_iters_override: int | None = None,
    load_from: str | Path | None = None,
    base_config_loader: Callable[[], Any] | None = None,
) -> Any:
    """Build the MMDetection config for one training phase.

    ``phase`` must be 1 (frozen backbone) or 2 (unfrozen). Duration and
    learning rate are taken from the locked ``maskrcnn.phase{1,2}_*`` keys —
    ``phase{n}_epochs`` is converted to the locked iteration count via
    ``ITERS_PER_LOCKED_EPOCH_UNIT`` (5 -> 5,000 iters, 20 -> 20,000 iters) —
    unless ``max_iters_override`` shrinks it for the stub plumbing pass.
    """

    if phase not in (1, 2):
        raise ValueError(f"phase must be 1 or 2, got {phase!r}")

    cfg = load_base_config(base_config_loader)

    mrcnn = config["maskrcnn"]
    img_size = config["preprocessing"]["input_size"]

    if phase == 1:
        frozen_stages = PHASE1_FROZEN_STAGES
        max_iters = mrcnn["phase1_epochs"] * ITERS_PER_LOCKED_EPOCH_UNIT
        lr = mrcnn["phase1_lr"]
    else:
        frozen_stages = PHASE2_FROZEN_STAGES
        max_iters = mrcnn["phase2_epochs"] * ITERS_PER_LOCKED_EPOCH_UNIT
        lr = mrcnn["phase2_lr"]
    if max_iters_override is not None:
        max_iters = max_iters_override

    # --- model head: retarget to the 10 road-damage classes + locked thresholds
    cfg.model.backbone.frozen_stages = frozen_stages
    apply_model_overrides(cfg, config)
    cfg.model.train_cfg.rcnn.sampler.num = mrcnn["roi_heads_batch"]

    # --- dataset wiring (COCO)
    metainfo = dict(classes=tuple(_class_names(config)))

    cfg.train_dataloader.batch_size = mrcnn["batch_size"]
    cfg.train_dataloader.num_workers = mrcnn["workers"]
    cfg.train_dataloader.dataset.metainfo = metainfo
    cfg.train_dataloader.dataset.data_root = str(data_root)
    cfg.train_dataloader.dataset.ann_file = train_ann
    cfg.train_dataloader.dataset.data_prefix = dict(img=train_prefix)

    cfg.val_dataloader.batch_size = 1
    cfg.val_dataloader.num_workers = mrcnn["workers"]
    cfg.val_dataloader.dataset.metainfo = metainfo
    cfg.val_dataloader.dataset.data_root = str(data_root)
    cfg.val_dataloader.dataset.ann_file = val_ann
    cfg.val_dataloader.dataset.data_prefix = dict(img=val_prefix)
    cfg.test_dataloader = cfg.val_dataloader

    val_ann_path = str(Path(data_root) / val_ann)
    cfg.val_evaluator.ann_file = val_ann_path
    cfg.test_evaluator = cfg.val_evaluator

    # --- optimizer: SGD from locked momentum / weight_decay / phase lr
    cfg.optim_wrapper.optimizer = dict(
        type="SGD",
        lr=lr,
        momentum=mrcnn["momentum"],
        weight_decay=mrcnn["weight_decay"],
    )

    # --- schedule: iteration-based loop per the locked 5,000/20,000-iter budget,
    # linear warmup then step decay, all in iteration units (not epochs)
    cfg.train_cfg = dict(
        type="IterBasedTrainLoop", max_iters=max_iters, val_interval=max_iters
    )
    cfg.train_dataloader.sampler = dict(type="InfiniteSampler", shuffle=True)

    warmup_iters = min(500, max(1, max_iters // 5))
    cfg.param_scheduler = [
        dict(
            type="LinearLR",
            start_factor=0.001,
            by_epoch=False,
            begin=0,
            end=warmup_iters,
        ),
        dict(
            type="MultiStepLR",
            by_epoch=False,
            begin=0,
            end=max_iters,
            milestones=_milestones(max_iters),
            gamma=0.1,
        ),
    ]

    # letterbox to the locked 640 input on both train and test pipelines
    _set_image_scale(cfg.train_pipeline, img_size)
    _set_image_scale(cfg.test_pipeline, img_size)
    cfg.train_dataloader.dataset.pipeline = cfg.train_pipeline
    cfg.val_dataloader.dataset.pipeline = cfg.test_pipeline
    cfg.test_dataloader.dataset.pipeline = cfg.test_pipeline

    cfg.default_hooks.checkpoint = dict(
        type="CheckpointHook", interval=max_iters, max_keep_ckpts=1, by_epoch=False
    )
    cfg.work_dir = str(work_dir)

    if load_from is not None:
        cfg.load_from = str(load_from)
    elif phase == 1 and mrcnn["pretrained"]:
        cfg.load_from = PRETRAINED_CHECKPOINT
    else:
        cfg.load_from = None

    return cfg


def train_phase(
    config: dict[str, Any],
    phase: int,
    *,
    data_root: str | Path | None = None,
    work_dir: str | Path = DEFAULT_WORK_DIR,
    train_ann: str = DEFAULT_TRAIN_ANN,
    train_prefix: str = DEFAULT_TRAIN_PREFIX,
    val_ann: str = DEFAULT_VAL_ANN,
    val_prefix: str = DEFAULT_VAL_PREFIX,
    max_iters_override: int | None = None,
    runner_builder: Callable[[Any], Any] | None = None,
    base_config_loader: Callable[[], Any] | None = None,
) -> Any:
    """Run one training phase and return its runner.

    Exists so the two phases can be submitted as separate HPC jobs: phase 2
    alone is the locked 20,000 iterations and a single job holding both phases
    can outrun a queue walltime limit. Phase 2 resolves phase 1's newest
    checkpoint from ``<work_dir>/phase1`` on its own, so the phase-2 job only
    needs phase 1's output directory to be present — a fresh process is fine.
    Finishing phase 2 also exports ``model_final.pth``, the CP3 artifact.

    ``data_root`` defaults to ``config["paths"]["data_splits"]`` so this
    always follows CP1's published split location rather than a stale
    hardcoded path.
    """

    if phase not in (1, 2):
        raise ValueError(f"phase must be 1 or 2, got {phase!r}")

    if data_root is None:
        data_root = config["paths"]["data_splits"]

    build_runner = runner_builder or _load_runner_builder()
    work_dir = Path(work_dir)
    phase_dir = work_dir / f"phase{phase}"

    load_from = None
    if phase == 2:
        load_from = _latest_checkpoint(work_dir / "phase1")

    cfg = setup_cfg(
        config,
        phase=phase,
        data_root=data_root,
        work_dir=phase_dir,
        train_ann=train_ann,
        train_prefix=train_prefix,
        val_ann=val_ann,
        val_prefix=val_prefix,
        max_iters_override=max_iters_override,
        load_from=load_from,
        base_config_loader=base_config_loader,
    )
    runner = build_runner(cfg)
    runner.train()

    if phase == 2:
        _export_model_final(phase_dir)
    return runner


def train(
    config: dict[str, Any],
    *,
    data_root: str | Path | None = None,
    work_dir: str | Path = DEFAULT_WORK_DIR,
    train_ann: str = DEFAULT_TRAIN_ANN,
    train_prefix: str = DEFAULT_TRAIN_PREFIX,
    val_ann: str = DEFAULT_VAL_ANN,
    val_prefix: str = DEFAULT_VAL_PREFIX,
    max_iters_override: int | None = None,
    runner_builder: Callable[[Any], Any] | None = None,
    base_config_loader: Callable[[], Any] | None = None,
) -> Any:
    """Run the full two-phase Mask R-CNN training and return the phase-2 runner.

    Phase 1 trains with the backbone frozen from the pretrained COCO weights
    for the locked 5,000 iters; phase 2 resumes from phase 1's final
    checkpoint with the backbone unfrozen for the locked 20,000 iters.

    ``data_root`` defaults to ``config["paths"]["data_splits"]`` (see
    ``train_phase``) when not passed explicitly.
    """

    if data_root is None:
        data_root = config["paths"]["data_splits"]

    phase_kwargs = dict(
        data_root=data_root,
        work_dir=work_dir,
        train_ann=train_ann,
        train_prefix=train_prefix,
        val_ann=val_ann,
        val_prefix=val_prefix,
        max_iters_override=max_iters_override,
        runner_builder=runner_builder,
        base_config_loader=base_config_loader,
    )
    train_phase(config, 1, **phase_kwargs)
    return train_phase(config, 2, **phase_kwargs)


def train_stub(
    config: dict[str, Any],
    *,
    data_root: str | Path = STUB_DATA_ROOT,
    work_dir: str | Path = DEFAULT_WORK_DIR,
    runner_builder: Callable[[Any], Any] | None = None,
    base_config_loader: Callable[[], Any] | None = None,
) -> Any:
    """Run the C2 stub plumbing pass: both phases, tiny iter budget, stub COCO data.

    Confirms phase 1 -> checkpoint -> phase 2 executes end-to-end. Won't
    converge on 20 images; that is expected (plumbing test, mirrors Track B).
    """

    return train(
        config,
        data_root=data_root,
        work_dir=work_dir,
        train_ann=STUB_ANN,
        train_prefix=STUB_PREFIX,
        val_ann=STUB_ANN,
        val_prefix=STUB_PREFIX,
        max_iters_override=STUB_MAX_ITERS,
        runner_builder=runner_builder,
        base_config_loader=base_config_loader,
    )


def _milestones(max_iters: int) -> list[int]:
    """Step-decay milestones scaled to this phase's iteration budget."""

    steps = sorted({round(0.7 * max_iters), round(0.9 * max_iters)})
    return [step for step in steps if 0 < step < max_iters] or [max(max_iters - 1, 1)]


def _latest_checkpoint(work_dir: str | Path) -> str:
    """Resolve the newest checkpoint MMEngine wrote for a finished phase."""

    work_dir = Path(work_dir)
    pointer = work_dir / "last_checkpoint"
    if pointer.is_file():
        return pointer.read_text(encoding="utf-8").strip()

    checkpoints = sorted(
        work_dir.glob("iter_*.pth"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {work_dir}")
    return str(checkpoints[-1])


def _export_model_final(phase2_dir: str | Path) -> str:
    """Copy phase 2's finished checkpoint to model_final.pth for CP3.

    val_interval is set to max_iters (validation, and thus MMEngine's "best"
    checkpoint, only ever fires once, at phase 2's final iteration), so the
    latest and best checkpoint are the same file here.
    """

    phase2_dir = Path(phase2_dir)
    best_ckpt = Path(_latest_checkpoint(phase2_dir))
    final_path = phase2_dir / MODEL_FINAL_FILENAME
    shutil.copy2(best_ckpt, final_path)
    return str(final_path)


def _load_runner_builder() -> Callable[[Any], Any]:
    from mmengine.runner import Runner

    return Runner.from_cfg
