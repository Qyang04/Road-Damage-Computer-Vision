"""Bounded and full MiT-B0 Mask2Former training entry points."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import importlib
import json
import platform
import pprint
from collections.abc import Callable, Mapping
from pathlib import Path
import subprocess
import sys
from typing import Any

from .config import prepare_mit_b0_mask2former_config
from .contracts import class_names_from_config
from .dataset import (
    InstanceDatasetSpec,
    build_dataset_config,
    inspect_coco_dataset,
)
from .pretrained import verify_mit_b0_checkpoint_file
from .official_fixture import OFFICIAL_MASK2FORMER_CONFIG


LOCKED_BATCH_SIZE = 1
LOCKED_LEARNING_RATE = 1e-5
LOCKED_WEIGHT_DECAY = 0.05
LOCKED_SEED = 42
OFFICIAL_BASE_BATCH_SIZE = 16

CheckpointVerifier = Callable[[Path], Mapping[str, object]]


@dataclass(frozen=True)
class TrainingRuntime:
    """Injectable OpenMMLab runner boundary for local unit verification."""

    load_config: Callable[[str], Any]
    build_runner: Callable[[Any], Any]


def execute_overfit_run(
    project_config: Mapping[str, Any],
    spec: InstanceDatasetSpec,
    *,
    manifest_path: str | Path,
    pretrained_checkpoint: str | Path,
    work_dir: str | Path,
    mode: str,
    resume: bool = False,
    device: int = 0,
    runtime: TrainingRuntime | None = None,
    checkpoint_verifier: CheckpointVerifier = verify_mit_b0_checkpoint_file,
    git_commit_getter: Callable[[], str] | None = None,
) -> dict[str, object]:
    """Build or run the bounded overfit job with pre-written audit artifacts."""

    if mode not in {"build", "smoke", "overfit"}:
        raise ValueError("training mode must be build, smoke, or overfit")
    if isinstance(device, bool) or device != 0:
        raise ValueError("the initial single-L4 training device must be 0")
    if resume and mode != "overfit":
        raise ValueError("resume is only valid for overfit mode")

    work_path = Path(work_dir).expanduser().resolve()
    if mode != "build" and not resume and any(work_path.glob("*.pth")):
        raise FileExistsError(
            f"work directory already contains checkpoints; use --resume or a new "
            f"directory: {work_path}"
        )
    resume_checkpoint = _latest_checkpoint(work_path) if resume else None
    resolved_runtime = runtime or _load_runtime()
    official_config = resolved_runtime.load_config(OFFICIAL_MASK2FORMER_CONFIG)
    max_iters_override = 1 if mode == "smoke" else None
    config, evidence = build_overfit_training_config(
        official_config,
        project_config,
        spec,
        manifest_path=manifest_path,
        pretrained_checkpoint=pretrained_checkpoint,
        work_dir=work_path,
        max_iters_override=max_iters_override,
        resume=resume,
        checkpoint_verifier=checkpoint_verifier,
    )
    if resume_checkpoint is not None:
        config["load_from"] = str(resume_checkpoint)

    return _execute_prepared_run(
        config,
        evidence,
        work_path=work_path,
        mode=mode,
        resume_checkpoint=resume_checkpoint,
        device=device,
        runtime=resolved_runtime,
        git_commit_getter=git_commit_getter,
    )


def execute_full_run(
    project_config: Mapping[str, Any],
    train_spec: InstanceDatasetSpec,
    *,
    validation_spec: InstanceDatasetSpec,
    pretrained_checkpoint: str | Path,
    work_dir: str | Path,
    resume: bool = False,
    device: int = 0,
    runtime: TrainingRuntime | None = None,
    checkpoint_verifier: CheckpointVerifier = verify_mit_b0_checkpoint_file,
    git_commit_getter: Callable[[], str] | None = None,
) -> dict[str, object]:
    """Run the fixed 50-epoch full-dataset engineering baseline."""

    from .full_training import build_full_training_config

    if isinstance(device, bool) or device != 0:
        raise ValueError("the initial single-L4 training device must be 0")
    work_path = Path(work_dir).expanduser().resolve()
    if not resume and any(work_path.glob("*.pth")):
        raise FileExistsError(
            f"work directory already contains checkpoints; use --resume or a new "
            f"directory: {work_path}"
        )
    resume_checkpoint = _latest_checkpoint(work_path) if resume else None
    resolved_runtime = runtime or _load_runtime()
    official_config = resolved_runtime.load_config(OFFICIAL_MASK2FORMER_CONFIG)
    config, evidence = build_full_training_config(
        official_config,
        project_config,
        train_spec,
        validation_spec=validation_spec,
        pretrained_checkpoint=pretrained_checkpoint,
        work_dir=work_path,
        resume=resume,
        checkpoint_verifier=checkpoint_verifier,
    )
    if resume_checkpoint is not None:
        config["load_from"] = str(resume_checkpoint)
    if evidence["train_query_capacity_exceeded"]:
        train_dataset = _mapping(evidence["train_dataset"], "train_dataset")
        print(
            "[WARNING] Training max instances/image "
            f"({train_dataset['max_instances_per_image']}) exceeds the "
            f"Mask2Former query capacity ({evidence['query_capacity']}). "
            "The run remains engineering-only.",
            file=sys.stderr,
        )
    return _execute_prepared_run(
        config,
        evidence,
        work_path=work_path,
        mode="real",
        resume_checkpoint=resume_checkpoint,
        device=device,
        runtime=resolved_runtime,
        git_commit_getter=git_commit_getter,
    )


def _execute_prepared_run(
    config: Any,
    evidence: Mapping[str, object],
    *,
    work_path: Path,
    mode: str,
    resume_checkpoint: Path | None,
    device: int,
    runtime: TrainingRuntime,
    git_commit_getter: Callable[[], str] | None,
) -> dict[str, object]:
    work_path.mkdir(parents=True, exist_ok=True)
    config_path = work_path / "resolved_config.py"
    _dump_config(config, config_path)
    run_manifest_path = work_path / "run_manifest.json"
    run_manifest: dict[str, object] = {
        **evidence,
        "status": "build_only" if mode == "build" else "started",
        "mode": mode,
        "device": device,
        "git_commit": (git_commit_getter or _git_commit)(),
        "hostname": platform.node(),
        "python_executable": sys.executable,
        "work_dir": str(work_path),
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "run_manifest": str(run_manifest_path),
        "started_at_utc": _utc_now(),
        "resumed_from": str(resume_checkpoint) if resume_checkpoint else None,
    }
    _write_json(run_manifest_path, run_manifest)
    report = {**run_manifest, "status": "pass", "runner_started": False}
    if mode == "build":
        return report
    try:
        runner = runtime.build_runner(config)
        runner.train()
        latest_checkpoint = _latest_checkpoint(work_path)
    except Exception as exc:
        _write_json(
            run_manifest_path,
            {
                **run_manifest,
                "status": "failed",
                "failed_at_utc": _utc_now(),
                "failure_type": type(exc).__name__,
                "failure_reason": str(exc),
            },
        )
        raise
    _write_json(
        run_manifest_path,
        {
            **run_manifest,
            "status": "finished",
            "finished_at_utc": _utc_now(),
            "latest_checkpoint": str(latest_checkpoint),
        },
    )
    return {
        **report,
        "runner_started": True,
        "latest_checkpoint": str(latest_checkpoint),
    }


def build_overfit_training_config(
    official_config: Any,
    project_config: Mapping[str, Any],
    spec: InstanceDatasetSpec,
    *,
    manifest_path: str | Path,
    pretrained_checkpoint: str | Path,
    work_dir: str | Path,
    max_iters_override: int | None = None,
    resume: bool = False,
    checkpoint_verifier: CheckpointVerifier = verify_mit_b0_checkpoint_file,
) -> tuple[Any, dict[str, object]]:
    """Build the plain, FP32, engineering-only 20-image overfit config."""

    settings = _locked_settings(project_config)
    class_names = class_names_from_config(project_config)
    if class_names != spec.classes:
        raise ValueError(
            "project classes must match the dataset class order exactly"
        )
    image_size = _positive_integer(
        _mapping(project_config.get("preprocessing"), "preprocessing").get(
            "input_size"
        ),
        "preprocessing.input_size",
    )
    manifest = _load_manifest(manifest_path, spec)
    verified_image_files = _verify_subset_image_files(
        spec,
        manifest["selected_image_ids"],
    )
    dataset_evidence = inspect_coco_dataset(spec)
    checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve()
    checkpoint_evidence = dict(checkpoint_verifier(checkpoint_path))
    if checkpoint_evidence.get("path") != str(checkpoint_path):
        raise ValueError("checkpoint verifier did not return the requested path")

    max_iters = (
        settings["overfit_max_iters"]
        if max_iters_override is None
        else _positive_integer(max_iters_override, "max_iters_override")
    )
    val_interval = min(settings["overfit_val_interval"], max_iters)
    checkpoint_interval = min(settings["checkpoint_interval"], max_iters)
    work_path = Path(work_dir).expanduser().resolve()

    config = _config_copy(official_config)
    model_config, architecture = prepare_mit_b0_mask2former_config(
        config,
        training_image_size=image_size,
        pretrained_checkpoint=checkpoint_path,
        num_things_classes=len(class_names),
    )
    config["model"] = model_config
    config["custom_imports"] = {
        "imports": ["src.models.mit_mask2former.backbone"],
        "allow_failed_imports": False,
    }
    config["default_scope"] = "mmdet"

    train_dataset = build_dataset_config(
        spec,
        transformed=True,
        image_size=image_size,
    )
    train_dataset["filter_cfg"] = {"filter_empty_gt": False, "min_size": 1}
    val_dataset = copy.deepcopy(train_dataset)
    val_dataset["test_mode"] = True
    config["train_dataloader"] = {
        "batch_size": settings["batch_size"],
        "num_workers": settings["workers"],
        "persistent_workers": settings["workers"] > 0,
        "drop_last": False,
        "sampler": {"type": "InfiniteSampler", "shuffle": True},
        "collate_fn": {"type": "pseudo_collate"},
        "dataset": train_dataset,
    }
    config["val_dataloader"] = {
        "batch_size": 1,
        "num_workers": settings["workers"],
        "persistent_workers": settings["workers"] > 0,
        "drop_last": False,
        "sampler": {"type": "DefaultSampler", "shuffle": False},
        "collate_fn": {"type": "pseudo_collate"},
        "dataset": val_dataset,
    }
    config["test_dataloader"] = copy.deepcopy(config["val_dataloader"])
    evaluator = {
        "type": "CocoMetric",
        "ann_file": str(spec.annotation_path),
        "metric": ["bbox", "segm"],
        "format_only": False,
    }
    config["val_evaluator"] = evaluator
    config["test_evaluator"] = copy.deepcopy(evaluator)

    config["optim_wrapper"] = _optimizer_config(settings)
    config["param_scheduler"] = []
    config["train_cfg"] = {
        "type": "IterBasedTrainLoop",
        "max_iters": max_iters,
        "val_interval": val_interval,
    }
    config["val_cfg"] = {"type": "ValLoop"}
    config["test_cfg"] = {"type": "TestLoop"}
    config["default_hooks"] = {
        "timer": {"type": "IterTimerHook"},
        "logger": {"type": "LoggerHook", "interval": min(10, max_iters)},
        "param_scheduler": {"type": "ParamSchedulerHook"},
        "checkpoint": {
            "type": "CheckpointHook",
            "by_epoch": False,
            "interval": checkpoint_interval,
            "save_last": True,
            "save_optimizer": True,
            "save_param_scheduler": True,
            "save_best": "coco/segm_mAP_50",
            "rule": "greater",
            "max_keep_ckpts": 3,
        },
    }
    config["log_processor"] = {
        "type": "LogProcessor",
        "window_size": min(10, max_iters),
        "by_epoch": False,
    }
    config["randomness"] = {
        "seed": settings["seed"],
        "deterministic": settings["strict_determinism"],
    }
    config["auto_scale_lr"] = {
        "enable": False,
        "base_batch_size": OFFICIAL_BASE_BATCH_SIZE,
    }
    config["work_dir"] = str(work_path)
    config["load_from"] = None
    config["resume"] = bool(resume)
    config["launcher"] = "none"

    return config, {
        "schema_version": "1.0",
        "status": "pass",
        "engineering_only": True,
        "dataset_name": spec.name,
        "subset_manifest": str(Path(manifest_path).expanduser().resolve()),
        "subset_annotation_sha256": manifest["subset_annotation_sha256"],
        "subset_size": manifest["subset_size"],
        "known_limitation": manifest["known_limitation"],
        "verified_image_files": verified_image_files,
        "max_instances_per_image": dataset_evidence["max_instances_per_image"],
        "pretrained_checkpoint": str(checkpoint_path),
        "pretrained_checkpoint_sha256": checkpoint_evidence.get("sha256"),
        "image_size": image_size,
        "batch_size": settings["batch_size"],
        "max_iters": max_iters,
        "val_interval": val_interval,
        "checkpoint_interval": checkpoint_interval,
        "optimizer": "AdamW",
        "learning_rate": settings["learning_rate"],
        "backbone_lr_multiplier": 0.1,
        "amp_enabled": False,
        "seed": settings["seed"],
        "strict_determinism_enabled": settings["strict_determinism"],
        "reproducibility_policy": "seeded_best_effort",
        "resume": bool(resume),
        "topology_loss_enabled": architecture["topology_loss_enabled"],
        "classes": list(class_names),
        "num_things_classes": len(class_names),
    }


def _optimizer_config(settings: Mapping[str, Any]) -> dict[str, object]:
    embedding_parameters = {"lr_mult": 1.0, "decay_mult": 0.0}
    return {
        "type": "OptimWrapper",
        "optimizer": {
            "type": "AdamW",
            "lr": settings["learning_rate"],
            "weight_decay": settings["weight_decay"],
            "eps": 1e-8,
            "betas": (0.9, 0.999),
        },
        "paramwise_cfg": {
            "custom_keys": {
                "backbone": {"lr_mult": 0.1, "decay_mult": 1.0},
                "query_embed": copy.deepcopy(embedding_parameters),
                "query_feat": copy.deepcopy(embedding_parameters),
                "level_embed": copy.deepcopy(embedding_parameters),
            },
            "norm_decay_mult": 0.0,
        },
        "clip_grad": {"max_norm": 0.01, "norm_type": 2},
    }


def _locked_settings(project_config: Mapping[str, Any]) -> dict[str, Any]:
    settings = _mapping(project_config.get("mit_mask2former"), "mit_mask2former")
    expected: dict[str, object] = {
        "batch_size": LOCKED_BATCH_SIZE,
        "learning_rate": LOCKED_LEARNING_RATE,
        "weight_decay": LOCKED_WEIGHT_DECAY,
        "seed": LOCKED_SEED,
        "strict_determinism": False,
        "amp": False,
    }
    for key, expected_value in expected.items():
        if settings.get(key) != expected_value:
            if key == "amp":
                raise ValueError("AMP must remain disabled for the first overfit run")
            raise ValueError(
                f"mit_mask2former.{key} must be {expected_value}; "
                f"observed {settings.get(key)!r}"
            )
    workers = _nonnegative_integer(settings.get("workers"), "workers")
    return {
        **expected,
        "workers": workers,
        "overfit_max_iters": _positive_integer(
            settings.get("overfit_max_iters"),
            "overfit_max_iters",
        ),
        "overfit_val_interval": _positive_integer(
            settings.get("overfit_val_interval"),
            "overfit_val_interval",
        ),
        "checkpoint_interval": _positive_integer(
            settings.get("checkpoint_interval"),
            "checkpoint_interval",
        ),
    }


def _load_manifest(path: str | Path, spec: InstanceDatasetSpec) -> Mapping[str, Any]:
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"overfit subset manifest not found: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("overfit subset manifest is not valid JSON") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("overfit subset manifest root must be a mapping")
    if payload.get("status") != "pass" or payload.get("engineering_only") is not True:
        raise ValueError("overfit subset manifest must be a passing engineering artifact")
    limitation = payload.get("known_limitation")
    if not isinstance(limitation, str) or not limitation.strip():
        raise ValueError("overfit subset manifest must record the known CP1 limitation")
    subset_size = _positive_integer(payload.get("subset_size"), "manifest subset_size")
    selected_ids = payload.get("selected_image_ids")
    if (
        not isinstance(selected_ids, list)
        or len(selected_ids) != subset_size
        or any(isinstance(item, bool) or not isinstance(item, int) for item in selected_ids)
        or len(set(selected_ids)) != len(selected_ids)
    ):
        raise ValueError("overfit subset manifest image IDs are invalid")
    observed_sha = _sha256_file(spec.annotation_path)
    if payload.get("subset_annotation_sha256") != observed_sha:
        raise ValueError(
            "overfit subset annotation SHA-256 does not match the manifest"
        )
    annotation_payload = json.loads(spec.annotation_path.read_text(encoding="utf-8"))
    images = annotation_payload.get("images") if isinstance(annotation_payload, Mapping) else None
    if not isinstance(images, list):
        raise ValueError("overfit subset annotations do not contain images")
    annotation_ids = {
        image.get("id") for image in images if isinstance(image, Mapping)
    }
    if annotation_ids != set(selected_ids):
        raise ValueError("overfit subset manifest image IDs do not match annotations")
    return payload


def _verify_subset_image_files(
    spec: InstanceDatasetSpec,
    selected_image_ids: object,
) -> int:
    if not isinstance(selected_image_ids, list):
        raise ValueError("overfit subset manifest image IDs are invalid")
    payload = json.loads(spec.annotation_path.read_text(encoding="utf-8"))
    images = payload.get("images") if isinstance(payload, Mapping) else None
    if not isinstance(images, list):
        raise ValueError("overfit subset annotations do not contain images")
    selected = set(selected_image_ids)
    verified = 0
    for image in images:
        if not isinstance(image, Mapping) or image.get("id") not in selected:
            continue
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            raise ValueError("overfit subset image file_name must be non-empty")
        image_path = (spec.image_root / file_name).resolve()
        if not image_path.is_relative_to(spec.image_root):
            raise ValueError("overfit subset image path escapes the image prefix")
        if not image_path.is_file():
            raise FileNotFoundError(f"subset image does not exist: {image_path}")
        verified += 1
    if verified != len(selected):
        raise ValueError("overfit subset image IDs do not resolve to unique files")
    return verified


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _config_copy(value: Any) -> Any:
    config = copy.deepcopy(value)
    if not callable(getattr(config, "get", None)) or not hasattr(
        config, "__setitem__"
    ):
        raise ValueError("official config copy must support get and item assignment")
    return config


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest_checkpoint(work_dir: Path) -> Path:
    pointer = work_dir / "last_checkpoint"
    if pointer.is_file():
        value = pointer.read_text(encoding="utf-8").strip()
        if value:
            direct = Path(value).expanduser()
            candidates = [
                direct.resolve(),
                (work_dir / direct).resolve(),
                (work_dir / direct.name).resolve(),
            ]
            for candidate in candidates:
                if candidate.is_file():
                    return candidate
    checkpoints = sorted(
        [*work_dir.glob("iter_*.pth"), *work_dir.glob("epoch_*.pth")],
        key=lambda path: _checkpoint_iteration(path),
    )
    if not checkpoints:
        raise FileNotFoundError(f"resume checkpoint not found under {work_dir}")
    return checkpoints[-1].resolve()


def _checkpoint_iteration(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", maxsplit=1)[1])
    except (IndexError, ValueError):
        return -1


def _dump_config(config: Any, path: Path) -> None:
    dump = getattr(config, "dump", None)
    if callable(dump):
        dump(str(path))
        return
    text = "\n\n".join(
        f"{key} = {pprint.pformat(value, sort_dicts=False)}"
        for key, value in config.items()
    )
    path.write_text(text + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("unable to resolve the current git commit") from exc


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _load_runtime() -> TrainingRuntime:  # pragma: no cover - OpenMMLab adapter
    from mmengine.hub import get_config  # type: ignore[reportMissingImports]
    from mmengine.runner import Runner  # type: ignore[reportMissingImports]
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]

    register_all_modules(init_default_scope=True)
    importlib.import_module("src.models.mit_mask2former.backbone")
    return TrainingRuntime(load_config=get_config, build_runner=Runner.from_cfg)
