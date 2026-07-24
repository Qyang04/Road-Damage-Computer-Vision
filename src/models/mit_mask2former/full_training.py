"""Fixed full-dataset configuration for MiT-B0 Mask2Former."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import prepare_mit_b0_mask2former_config
from .contracts import class_names_from_config
from .dataset import (
    InstanceDatasetSpec,
    build_dataset_config,
    inspect_coco_dataset,
)
from .pretrained import verify_mit_b0_checkpoint_file
from .trainer import (
    CheckpointVerifier,
    OFFICIAL_BASE_BATCH_SIZE,
    _config_copy,
    _locked_settings,
    _mapping,
    _optimizer_config,
    _positive_integer,
)


LOCKED_FULL_EPOCHS = 50
LOCKED_FULL_VAL_INTERVAL = 1
LOCKED_FULL_CHECKPOINT_INTERVAL = 5
RECORDED_OVERFIT_BEST_MASK_AP50 = 0.223
REQUIRED_OVERFIT_MASK_AP50 = 0.8


def build_full_training_config(
    official_config: Any,
    project_config: Mapping[str, Any],
    train_spec: InstanceDatasetSpec,
    *,
    validation_spec: InstanceDatasetSpec,
    pretrained_checkpoint: str | Path,
    work_dir: str | Path,
    resume: bool = False,
    checkpoint_verifier: CheckpointVerifier = verify_mit_b0_checkpoint_file,
) -> tuple[Any, dict[str, object]]:
    """Build the fixed, untuned 50-epoch full-dataset engineering config."""

    settings = _locked_full_settings(project_config)
    class_names = class_names_from_config(project_config)
    if class_names != train_spec.classes or class_names != validation_spec.classes:
        raise ValueError(
            "project classes must match both dataset split class orders exactly"
        )
    if train_spec.annotation_path == validation_spec.annotation_path:
        raise ValueError("training and validation annotations must be different")
    image_size = _positive_integer(
        _mapping(project_config.get("preprocessing"), "preprocessing").get(
            "input_size"
        ),
        "preprocessing.input_size",
    )
    train_evidence = inspect_coco_dataset(train_spec)
    validation_evidence = inspect_coco_dataset(validation_spec)
    checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve()
    checkpoint_evidence = dict(checkpoint_verifier(checkpoint_path))
    if checkpoint_evidence.get("path") != str(checkpoint_path):
        raise ValueError("checkpoint verifier did not return the requested path")

    config = _config_copy(official_config)
    model_config, architecture = prepare_mit_b0_mask2former_config(
        config,
        training_image_size=image_size,
        pretrained_checkpoint=checkpoint_path,
        num_things_classes=len(class_names),
    )
    query_capacity = _positive_integer(
        _mapping(model_config.get("panoptic_head"), "model.panoptic_head").get(
            "num_queries"
        ),
        "model.panoptic_head.num_queries",
    )
    train_max_instances = _positive_integer(
        train_evidence.get("max_instances_per_image"),
        "train max_instances_per_image",
    )
    config["model"] = model_config
    config["custom_imports"] = {
        "imports": ["src.models.mit_mask2former.backbone"],
        "allow_failed_imports": False,
    }
    config["default_scope"] = "mmdet"
    _configure_data(
        config,
        train_spec=train_spec,
        validation_spec=validation_spec,
        image_size=image_size,
        batch_size=settings["batch_size"],
        workers=settings["workers"],
    )
    _configure_optimization(config, settings)
    _configure_runtime(
        config,
        settings,
        work_dir=work_dir,
        resume=resume,
    )
    return config, _full_run_evidence(
        settings,
        train_spec=train_spec,
        validation_spec=validation_spec,
        train_evidence=train_evidence,
        validation_evidence=validation_evidence,
        checkpoint_path=checkpoint_path,
        checkpoint_evidence=checkpoint_evidence,
        architecture=architecture,
        class_names=class_names,
        image_size=image_size,
        query_capacity=query_capacity,
        train_max_instances=train_max_instances,
        resume=resume,
    )


def _configure_data(
    config: Any,
    *,
    train_spec: InstanceDatasetSpec,
    validation_spec: InstanceDatasetSpec,
    image_size: int,
    batch_size: int,
    workers: int,
) -> None:
    train_dataset = build_dataset_config(
        train_spec,
        transformed=True,
        image_size=image_size,
    )
    train_dataset["filter_cfg"] = {"filter_empty_gt": False, "min_size": 1}
    validation_dataset = build_dataset_config(
        validation_spec,
        transformed=True,
        image_size=image_size,
    )
    validation_dataset["filter_cfg"] = {
        "filter_empty_gt": False,
        "min_size": 1,
    }
    validation_dataset["test_mode"] = True
    config["train_dataloader"] = _training_dataloader(
        train_dataset,
        batch_size=batch_size,
        workers=workers,
    )
    config["val_dataloader"] = _validation_dataloader(
        validation_dataset,
        workers=workers,
    )
    config["test_dataloader"] = None
    config["val_evaluator"] = {
        "type": "CocoMetric",
        "ann_file": str(validation_spec.annotation_path),
        "metric": ["bbox", "segm"],
        "format_only": False,
    }
    config["test_evaluator"] = None


def _configure_optimization(
    config: Any,
    settings: Mapping[str, Any],
) -> None:
    config["optim_wrapper"] = _optimizer_config(settings)
    config["param_scheduler"] = []


def _configure_runtime(
    config: Any,
    settings: Mapping[str, Any],
    *,
    work_dir: str | Path,
    resume: bool,
) -> None:
    config["train_cfg"] = {
        "type": "EpochBasedTrainLoop",
        "max_epochs": settings["full_epochs"],
        "val_interval": settings["full_val_interval"],
    }
    config["val_cfg"] = {
        "type": "ValLoop",
        "fp16": settings["validation_fp16"],
    }
    config["test_cfg"] = None
    config["default_hooks"] = {
        "timer": {"type": "IterTimerHook"},
        "logger": {"type": "LoggerHook", "interval": 10},
        "param_scheduler": {"type": "ParamSchedulerHook"},
        "checkpoint": {
            "type": "CheckpointHook",
            "by_epoch": True,
            "interval": settings["full_checkpoint_interval"],
            "save_last": True,
            "save_optimizer": True,
            "save_param_scheduler": True,
            "save_best": "coco/segm_mAP",
            "rule": "greater",
            "max_keep_ckpts": 3,
        },
        "sampler_seed": {"type": "DistSamplerSeedHook"},
        "visualization": {"type": "DetVisualizationHook"},
    }
    config["log_processor"] = {
        "type": "LogProcessor",
        "window_size": 10,
        "by_epoch": True,
    }
    config["randomness"] = {
        "seed": settings["seed"],
        "deterministic": settings["strict_determinism"],
    }
    config["auto_scale_lr"] = {
        "enable": False,
        "base_batch_size": OFFICIAL_BASE_BATCH_SIZE,
    }
    config["work_dir"] = str(Path(work_dir).expanduser().resolve())
    config["load_from"] = None
    config["resume"] = bool(resume)
    config["launcher"] = "none"


def _full_run_evidence(
    settings: Mapping[str, Any],
    *,
    train_spec: InstanceDatasetSpec,
    validation_spec: InstanceDatasetSpec,
    train_evidence: Mapping[str, object],
    validation_evidence: Mapping[str, object],
    checkpoint_path: Path,
    checkpoint_evidence: Mapping[str, object],
    architecture: Mapping[str, object],
    class_names: tuple[str, ...],
    image_size: int,
    query_capacity: int,
    train_max_instances: int,
    resume: bool,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "status": "pass",
        "mode": "real",
        "engineering_only": settings["full_training_engineering_only"],
        "known_limitation": (
            "The bounded overfit gate did not reach the required mask AP50; this "
            "untuned full run is diagnostic and not a final scientific result."
        ),
        "overfit_gate_passed": settings["overfit_gate_passed"],
        "overfit_best_mask_ap50": settings["overfit_best_mask_ap50"],
        "overfit_required_mask_ap50": settings["overfit_required_mask_ap50"],
        "overfit_gate_override_reason": settings["overfit_gate_override_reason"],
        "train_dataset": _dataset_run_evidence(train_spec, train_evidence),
        "validation_dataset": _dataset_run_evidence(
            validation_spec,
            validation_evidence,
        ),
        "held_out_test_evaluated": False,
        "query_capacity": query_capacity,
        "train_query_capacity_exceeded": train_max_instances > query_capacity,
        "pretrained_checkpoint": str(checkpoint_path),
        "pretrained_checkpoint_sha256": checkpoint_evidence.get("sha256"),
        "image_size": image_size,
        "batch_size": settings["batch_size"],
        "epochs": settings["full_epochs"],
        "validation_interval_epochs": settings["full_val_interval"],
        "checkpoint_interval_epochs": settings["full_checkpoint_interval"],
        "best_checkpoint_metric": "coco/segm_mAP",
        "optimizer": "AdamW",
        "learning_rate": settings["learning_rate"],
        "backbone_lr_multiplier": 0.1,
        "amp_enabled": False,
        "training_amp_enabled": False,
        "validation_fp16_enabled": settings["validation_fp16"],
        "seed": settings["seed"],
        "strict_determinism_enabled": settings["strict_determinism"],
        "reproducibility_policy": "seeded_best_effort",
        "resume": bool(resume),
        "topology_loss_enabled": architecture["topology_loss_enabled"],
        "classes": list(class_names),
        "num_things_classes": len(class_names),
    }


def _training_dataloader(
    dataset: Mapping[str, object],
    *,
    batch_size: int,
    workers: int,
) -> dict[str, object]:
    return {
        "batch_size": batch_size,
        "num_workers": workers,
        "persistent_workers": workers > 0,
        "drop_last": False,
        "sampler": {"type": "DefaultSampler", "shuffle": True},
        "collate_fn": {"type": "pseudo_collate"},
        "dataset": dataset,
    }


def _validation_dataloader(
    dataset: Mapping[str, object],
    *,
    workers: int,
) -> dict[str, object]:
    return {
        "batch_size": 1,
        "num_workers": workers,
        "persistent_workers": workers > 0,
        "drop_last": False,
        "sampler": {"type": "DefaultSampler", "shuffle": False},
        "collate_fn": {"type": "pseudo_collate"},
        "dataset": dataset,
    }


def _dataset_run_evidence(
    spec: InstanceDatasetSpec,
    inspection: Mapping[str, object],
) -> dict[str, object]:
    return {
        **spec.as_dict(),
        "annotation_path": inspection["annotation_path"],
        "annotation_sha256": inspection["annotation_sha256"],
        "images": inspection["images"],
        "annotations": inspection["annotations"],
        "max_instances_per_image": inspection["max_instances_per_image"],
    }


def _locked_full_settings(project_config: Mapping[str, Any]) -> dict[str, Any]:
    settings = _mapping(project_config.get("mit_mask2former"), "mit_mask2former")
    locked = _locked_settings(project_config)
    expected: dict[str, object] = {
        "full_epochs": LOCKED_FULL_EPOCHS,
        "full_val_interval": LOCKED_FULL_VAL_INTERVAL,
        "full_checkpoint_interval": LOCKED_FULL_CHECKPOINT_INTERVAL,
        "full_training_engineering_only": True,
        "validation_fp16": True,
        "overfit_gate_passed": False,
        "overfit_best_mask_ap50": RECORDED_OVERFIT_BEST_MASK_AP50,
        "overfit_required_mask_ap50": REQUIRED_OVERFIT_MASK_AP50,
    }
    for key, expected_value in expected.items():
        if settings.get(key) != expected_value:
            raise ValueError(
                f"mit_mask2former.{key} must be {expected_value}; "
                f"observed {settings.get(key)!r}"
            )
    reason = settings.get("overfit_gate_override_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "mit_mask2former.overfit_gate_override_reason must be non-empty"
        )
    return {
        **locked,
        **expected,
        "overfit_gate_override_reason": reason.strip(),
    }
