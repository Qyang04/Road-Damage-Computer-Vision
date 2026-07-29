"""Tests for bounded and full MiT-B0 Mask2Former training configurations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest  # type: ignore[reportMissingImports]
import yaml

from src.models.mit_mask2former.contracts import ROAD_DAMAGE_CLASSES
from src.models.mit_mask2former.dataset import InstanceDatasetSpec
from src.models.mit_mask2former.full_training import build_full_training_config
from src.models.mit_mask2former.trainer import (
    TrainingRuntime,
    build_overfit_training_config,
    execute_full_run,
    execute_overfit_run,
)


class FakeConfig(dict[str, Any]):
    def __init__(self, model: dict[str, Any], filename: Path) -> None:
        super().__init__(model=model)
        self.filename = str(filename)


class FakeMMEngineConfig:
    """Minimal non-Mapping wrapper matching MMEngine Config's used surface."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config

    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._config[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._config[key] = value

    def items(self) -> Any:
        return self._config.items()


def _official_config(tmp_path: Path) -> FakeConfig:
    source = tmp_path / "official_mask2former.py"
    source.write_text("# official config fixture\n", encoding="utf-8")
    return FakeConfig(
        {
            "type": "Mask2Former",
            "data_preprocessor": {
                "type": "DetDataPreprocessor",
                "pad_size_divisor": 32,
                "pad_mask": True,
                "mask_pad_value": 0,
                "batch_augments": [
                    {
                        "type": "BatchFixedSizePad",
                        "size": (1024, 1024),
                        "img_pad_value": 0,
                        "pad_mask": True,
                        "mask_pad_value": 0,
                        "pad_seg": False,
                    }
                ],
            },
            "backbone": {
                "type": "ResNet",
                "depth": 50,
                "init_cfg": {
                    "type": "Pretrained",
                    "checkpoint": "torchvision://resnet50",
                },
            },
            "panoptic_head": {
                "type": "Mask2FormerHead",
                "in_channels": [256, 512, 1024, 2048],
                "strides": [4, 8, 16, 32],
                "feat_channels": 256,
                "out_channels": 256,
                "num_things_classes": 80,
                "num_stuff_classes": 0,
                "num_queries": 100,
                "num_transformer_feat_level": 3,
                "pixel_decoder": {
                    "type": "MSDeformAttnPixelDecoder",
                    "num_outs": 3,
                },
                "loss_cls": {"class_weight": [1.0] * 80 + [0.1]},
            },
            "panoptic_fusion_head": {
                "type": "MaskFormerFusionHead",
                "num_things_classes": 80,
                "num_stuff_classes": 0,
            },
        },
        source,
    )


def _project_config() -> dict[str, Any]:
    return {
        "classes": {index: name for index, name in enumerate(ROAD_DAMAGE_CLASSES)},
        "preprocessing": {"input_size": 640},
        "mit_mask2former": {
            "score_threshold": 0.05,
            "device": 0,
            "batch_size": 1,
            "workers": 2,
            "learning_rate": 0.00001,
            "weight_decay": 0.05,
            "overfit_max_iters": 1000,
            "overfit_val_interval": 100,
            "checkpoint_interval": 100,
            "full_epochs": 50,
            "full_val_interval": 1,
            "full_checkpoint_interval": 5,
            "full_training_engineering_only": True,
            "validation_fp16": True,
            "overfit_gate_passed": False,
            "overfit_best_mask_ap50": 0.223,
            "overfit_required_mask_ap50": 0.8,
            "overfit_gate_override_reason": (
                "User-authorized untuned engineering baseline after the bounded "
                "overfit gate underperformed."
            ),
            "seed": 42,
            "strict_determinism": False,
            "amp": False,
        },
    }


def _write_subset(root: Path) -> tuple[InstanceDatasetSpec, Path]:
    image_dir = root / "train" / "images"
    image_dir.mkdir(parents=True)
    images = []
    annotations = []
    for image_id in range(1, 21):
        file_name = f"img_{image_id:06d}.jpg"
        (image_dir / file_name).write_bytes(b"image")
        images.append(
            {"id": image_id, "file_name": file_name, "width": 640, "height": 640}
        )
        annotations.append(
            {
                "id": 1000 + image_id,
                "image_id": image_id,
                "category_id": (image_id - 1) % len(ROAD_DAMAGE_CLASSES),
                "bbox": [10, 10, 40, 40],
                "area": 1600,
                "iscrowd": 0,
                "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]],
            }
        )
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": index, "name": name}
            for index, name in enumerate(ROAD_DAMAGE_CLASSES)
        ],
    }
    annotation_path = root / "overfit" / "annotations.json"
    annotation_path.parent.mkdir()
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    annotation_sha = hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    manifest = root / "overfit" / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "pass",
                "engineering_only": True,
                "subset_size": 20,
                "seed": 42,
                "selected_image_ids": list(range(1, 21)),
                "subset_annotation_sha256": annotation_sha,
                "known_limitation": "CP1 masks are engineering-only box-like targets.",
            }
        ),
        encoding="utf-8",
    )
    return (
        InstanceDatasetSpec(
            name="current-cp1-overfit",
            data_root=root,
            ann_file="overfit/annotations.json",
            image_prefix="train/images",
        ),
        manifest,
    )


def _write_full_splits(
    root: Path,
) -> tuple[InstanceDatasetSpec, InstanceDatasetSpec]:
    categories = [
        {"id": index, "name": name}
        for index, name in enumerate(ROAD_DAMAGE_CLASSES)
    ]
    specs = []
    for split in ("train", "val"):
        image_dir = root / split / "images"
        image_dir.mkdir(parents=True)
        images = []
        annotations = []
        for image_id in range(1, 4):
            file_name = f"{split}_{image_id:06d}.jpg"
            (image_dir / file_name).write_bytes(b"image")
            images.append(
                {
                    "id": image_id,
                    "file_name": file_name,
                    "width": 640,
                    "height": 640,
                }
            )
            annotations.append(
                {
                    "id": 1000 + image_id,
                    "image_id": image_id,
                    "category_id": (image_id - 1) % len(ROAD_DAMAGE_CLASSES),
                    "bbox": [10, 10, 40, 40],
                    "area": 1600,
                    "iscrowd": 0,
                    "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]],
                }
            )
        (root / split / "annotations.json").write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": categories,
                }
            ),
            encoding="utf-8",
        )
        specs.append(
            InstanceDatasetSpec(
                name=f"stage-b-six-class-{split}",
                data_root=root,
                ann_file=f"{split}/annotations.json",
                image_prefix=f"{split}/images",
            )
        )
    return cast(tuple[InstanceDatasetSpec, InstanceDatasetSpec], tuple(specs))


def _checkpoint_verifier(path: Path) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "sha256": "verified-checkpoint-sha",
        "bytes": path.stat().st_size,
    }


def test_project_config_freezes_bounded_overfit_settings() -> None:
    project = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    assert project["mit_mask2former"] == {
        "score_threshold": 0.05,
        "device": 0,
        "batch_size": 1,
        "workers": 2,
        "learning_rate": 0.00001,
        "weight_decay": 0.05,
        "overfit_max_iters": 1000,
        "overfit_val_interval": 100,
        "checkpoint_interval": 100,
        "full_epochs": 50,
        "full_val_interval": 1,
        "full_checkpoint_interval": 5,
        "full_training_engineering_only": True,
        "validation_fp16": True,
        "overfit_gate_passed": False,
        "overfit_best_mask_ap50": 0.223,
        "overfit_required_mask_ap50": 0.8,
        "overfit_gate_override_reason": (
            "User-authorized untuned engineering baseline after the bounded "
            "overfit gate underperformed."
        ),
        "seed": 42,
        "strict_determinism": False,
        "amp": False,
    }


def test_build_overfit_config_locks_plain_fp32_training(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    work_dir = tmp_path / "run"

    config, evidence = build_overfit_training_config(
        _official_config(tmp_path),
        _project_config(),
        spec,
        manifest_path=manifest,
        pretrained_checkpoint=checkpoint,
        work_dir=work_dir,
        checkpoint_verifier=_checkpoint_verifier,
    )

    model = cast(dict[str, Any], config["model"])
    assert model["backbone"] == {
        "type": "MiTB0Backbone",
        "init_cfg": {"type": "Pretrained", "checkpoint": str(checkpoint.resolve())},
        "with_cp": False,
    }
    assert "topology_head" not in model
    assert config["custom_imports"] == {
        "imports": ["src.models.mit_mask2former.backbone"],
        "allow_failed_imports": False,
    }
    assert config["train_cfg"] == {
        "type": "IterBasedTrainLoop",
        "max_iters": 1000,
        "val_interval": 100,
    }
    assert config["val_cfg"] == {"type": "ValLoop"}
    assert config["test_cfg"] == {"type": "TestLoop"}
    assert config["optim_wrapper"] == {
        "type": "OptimWrapper",
        "optimizer": {
            "type": "AdamW",
            "lr": 0.00001,
            "weight_decay": 0.05,
            "eps": 1e-8,
            "betas": (0.9, 0.999),
        },
        "paramwise_cfg": {
            "custom_keys": {
                "backbone": {"lr_mult": 0.1, "decay_mult": 1.0},
                "query_embed": {"lr_mult": 1.0, "decay_mult": 0.0},
                "query_feat": {"lr_mult": 1.0, "decay_mult": 0.0},
                "level_embed": {"lr_mult": 1.0, "decay_mult": 0.0},
            },
            "norm_decay_mult": 0.0,
        },
        "clip_grad": {"max_norm": 0.01, "norm_type": 2},
    }
    assert config["param_scheduler"] == []
    assert config["default_hooks"]["checkpoint"] == {
        "type": "CheckpointHook",
        "by_epoch": False,
        "interval": 100,
        "save_last": True,
        "save_optimizer": True,
        "save_param_scheduler": True,
        "save_best": "coco/segm_mAP_50",
        "rule": "greater",
        "max_keep_ckpts": 3,
    }
    assert config["randomness"] == {"seed": 42, "deterministic": False}
    assert config["resume"] is False
    assert config["load_from"] is None
    assert config["work_dir"] == str(work_dir.resolve())
    assert config["auto_scale_lr"] == {"enable": False, "base_batch_size": 16}

    train_loader = cast(dict[str, Any], config["train_dataloader"])
    train_dataset = cast(dict[str, Any], train_loader["dataset"])
    assert train_loader["batch_size"] == 1
    assert train_loader["sampler"] == {"type": "InfiniteSampler", "shuffle": True}
    assert train_dataset["ann_file"] == "overfit/annotations.json"
    assert train_dataset["data_prefix"] == {"img": "train/images/"}
    assert train_dataset["filter_cfg"] == {
        "filter_empty_gt": False,
        "min_size": 1,
    }
    assert [step["type"] for step in train_dataset["pipeline"]] == [
        "LoadImageFromFile",
        "LoadAnnotations",
        "Resize",
        "PackDetInputs",
    ]
    assert all(step["type"] != "Pad" for step in train_dataset["pipeline"])
    assert not any(
        step["type"].startswith("Random") for step in train_dataset["pipeline"]
    )
    val_dataset = cast(
        dict[str, Any], cast(dict[str, Any], config["val_dataloader"])["dataset"]
    )
    assert val_dataset["test_mode"] is True
    assert config["val_evaluator"]["metric"] == ["bbox", "segm"]
    assert config["test_dataloader"] == config["val_dataloader"]
    assert config["test_evaluator"] == config["val_evaluator"]

    assert evidence["status"] == "pass"
    assert evidence["engineering_only"] is True
    assert evidence["amp_enabled"] is False
    assert evidence["topology_loss_enabled"] is False
    assert evidence["subset_size"] == 20
    assert evidence["verified_image_files"] == 20
    assert evidence["pretrained_checkpoint_sha256"] == "verified-checkpoint-sha"
    assert evidence["optimizer"] == "AdamW"
    assert evidence["seed"] == 42
    assert evidence["strict_determinism_enabled"] is False
    assert evidence["reproducibility_policy"] == "seeded_best_effort"
    assert evidence["known_limitation"] == (
        "CP1 masks are engineering-only box-like targets."
    )


def test_build_full_config_locks_50_epoch_engineering_baseline(
    tmp_path: Path,
) -> None:
    train_spec, val_spec = _write_full_splits(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    work_dir = tmp_path / "full-run"

    config, evidence = build_full_training_config(
        _official_config(tmp_path),
        _project_config(),
        train_spec,
        validation_spec=val_spec,
        pretrained_checkpoint=checkpoint,
        work_dir=work_dir,
        checkpoint_verifier=_checkpoint_verifier,
    )

    model = cast(dict[str, Any], config["model"])
    assert model["backbone"]["type"] == "MiTB0Backbone"
    assert "topology_head" not in model
    assert config["train_cfg"] == {
        "type": "EpochBasedTrainLoop",
        "max_epochs": 50,
        "val_interval": 1,
    }
    assert config["val_cfg"] == {"type": "ValLoop", "fp16": True}
    assert config["test_cfg"] is None
    assert config["param_scheduler"] == []
    assert config["optim_wrapper"]["optimizer"] == {
        "type": "AdamW",
        "lr": 0.00001,
        "weight_decay": 0.05,
        "eps": 1e-8,
        "betas": (0.9, 0.999),
    }
    assert config["optim_wrapper"]["paramwise_cfg"]["custom_keys"]["backbone"] == {
        "lr_mult": 0.1,
        "decay_mult": 1.0,
    }
    assert config["default_hooks"]["checkpoint"] == {
        "type": "CheckpointHook",
        "by_epoch": True,
        "interval": 5,
        "save_last": True,
        "save_optimizer": True,
        "save_param_scheduler": True,
        "save_best": "coco/segm_mAP",
        "rule": "greater",
        "max_keep_ckpts": 3,
    }
    assert config["log_processor"]["by_epoch"] is True
    assert config["randomness"] == {"seed": 42, "deterministic": False}
    assert config["resume"] is False
    assert config["load_from"] is None
    assert config["work_dir"] == str(work_dir.resolve())

    train_loader = cast(dict[str, Any], config["train_dataloader"])
    train_dataset = cast(dict[str, Any], train_loader["dataset"])
    val_loader = cast(dict[str, Any], config["val_dataloader"])
    val_dataset = cast(dict[str, Any], val_loader["dataset"])
    assert train_loader["batch_size"] == 1
    assert train_loader["sampler"] == {"type": "DefaultSampler", "shuffle": True}
    assert train_dataset["ann_file"] == "train/annotations.json"
    assert train_dataset["data_prefix"] == {"img": "train/images/"}
    assert train_dataset["filter_cfg"]["filter_empty_gt"] is False
    assert val_dataset["ann_file"] == "val/annotations.json"
    assert val_dataset["data_prefix"] == {"img": "val/images/"}
    assert val_dataset["test_mode"] is True
    assert val_dataset["filter_cfg"]["filter_empty_gt"] is False
    assert config["val_evaluator"]["ann_file"] == str(
        val_spec.annotation_path
    )
    assert config["test_dataloader"] is None
    assert config["test_evaluator"] is None
    assert "test/annotations.json" not in repr(config)

    assert evidence["status"] == "pass"
    assert evidence["mode"] == "real"
    assert evidence["engineering_only"] is True
    assert evidence["overfit_gate_passed"] is False
    assert evidence["overfit_best_mask_ap50"] == 0.223
    assert evidence["overfit_required_mask_ap50"] == 0.8
    assert evidence["epochs"] == 50
    assert evidence["validation_interval_epochs"] == 1
    assert evidence["checkpoint_interval_epochs"] == 5
    assert evidence["best_checkpoint_metric"] == "coco/segm_mAP"
    assert evidence["train_dataset"]["name"] == "stage-b-six-class-train"
    assert evidence["validation_dataset"]["name"] == "stage-b-six-class-val"
    assert evidence["classes"] == list(ROAD_DAMAGE_CLASSES)
    assert evidence["num_things_classes"] == len(ROAD_DAMAGE_CLASSES)
    assert evidence["amp_enabled"] is False
    assert evidence["training_amp_enabled"] is False
    assert evidence["validation_fp16_enabled"] is True
    assert evidence["topology_loss_enabled"] is False
    assert evidence["held_out_test_evaluated"] is False
    assert evidence["query_capacity"] == 100
    assert evidence["train_query_capacity_exceeded"] is False


def test_build_overfit_config_accepts_mmengine_config_wrapper(
    tmp_path: Path,
) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    official_config = FakeMMEngineConfig(dict(_official_config(tmp_path)))

    config, _ = build_overfit_training_config(
        official_config,
        _project_config(),
        spec,
        manifest_path=manifest,
        pretrained_checkpoint=checkpoint,
        work_dir=tmp_path / "run",
        checkpoint_verifier=_checkpoint_verifier,
    )

    assert isinstance(config, FakeMMEngineConfig)
    assert config["model"]["backbone"]["type"] == "MiTB0Backbone"
    assert config["train_cfg"]["max_iters"] == 1000


def test_smoke_override_shrinks_intervals_without_changing_defaults(
    tmp_path: Path,
) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")

    config, evidence = build_overfit_training_config(
        _official_config(tmp_path),
        _project_config(),
        spec,
        manifest_path=manifest,
        pretrained_checkpoint=checkpoint,
        work_dir=tmp_path / "smoke",
        max_iters_override=1,
        checkpoint_verifier=_checkpoint_verifier,
    )

    assert config["train_cfg"] == {
        "type": "IterBasedTrainLoop",
        "max_iters": 1,
        "val_interval": 1,
    }
    assert config["default_hooks"]["checkpoint"]["interval"] == 1
    assert evidence["max_iters"] == 1


def test_overfit_config_rejects_manifest_annotation_drift(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_payload["subset_annotation_sha256"] = "0" * 64
    manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")

    with pytest.raises(ValueError, match="annotation SHA-256"):
        build_overfit_training_config(
            _official_config(tmp_path),
            _project_config(),
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=checkpoint,
            work_dir=tmp_path / "run",
            checkpoint_verifier=_checkpoint_verifier,
        )


def test_overfit_config_checks_every_subset_image_file(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    (spec.image_root / "img_000020.jpg").unlink()

    with pytest.raises(FileNotFoundError, match="subset image does not exist"):
        build_overfit_training_config(
            _official_config(tmp_path),
            _project_config(),
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=checkpoint,
            work_dir=tmp_path / "run",
            checkpoint_verifier=_checkpoint_verifier,
        )


def test_overfit_config_rejects_project_class_drift(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    project = _project_config()
    project["classes"][3] = "wrong"

    with pytest.raises(ValueError, match="classes must match"):
        build_overfit_training_config(
            _official_config(tmp_path),
            project,
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=checkpoint,
            work_dir=tmp_path / "run",
            checkpoint_verifier=_checkpoint_verifier,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("batch_size", 2, "batch_size must be 1"),
        ("amp", True, "AMP must remain disabled"),
        ("learning_rate", 0.0001, "learning_rate must be 1e-05"),
        ("seed", 7, "seed must be 42"),
        ("strict_determinism", True, "strict_determinism must be False"),
    ],
)
def test_overfit_config_rejects_unapproved_training_drift(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    project_config = _project_config()
    project_config["mit_mask2former"][field] = value

    with pytest.raises(ValueError, match=message):
        build_overfit_training_config(
            _official_config(tmp_path),
            project_config,
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=checkpoint,
            work_dir=tmp_path / "run",
            checkpoint_verifier=_checkpoint_verifier,
        )


class FakeRunner:
    def __init__(self, config: dict[str, Any], *, fail: bool = False) -> None:
        self.config = config
        self.fail = fail
        self.train_called = False

    def train(self) -> None:
        self.train_called = True
        work_dir = Path(self.config["work_dir"])
        work_dir.mkdir(parents=True, exist_ok=True)
        if self.fail:
            raise RuntimeError("training failed")
        train_cfg = self.config["train_cfg"]
        if train_cfg["type"] == "EpochBasedTrainLoop":
            checkpoint = work_dir / f"epoch_{train_cfg['max_epochs']}.pth"
        else:
            checkpoint = work_dir / f"iter_{train_cfg['max_iters']}.pth"
        checkpoint.write_bytes(b"checkpoint")
        (work_dir / "last_checkpoint").write_text(
            str(checkpoint.resolve()),
            encoding="utf-8",
        )


def _training_runtime(
    tmp_path: Path,
    runners: list[FakeRunner],
    *,
    fail: bool = False,
) -> TrainingRuntime:
    def build_runner(config: dict[str, Any]) -> FakeRunner:
        runner = FakeRunner(config, fail=fail)
        runners.append(runner)
        return runner

    return TrainingRuntime(
        load_config=lambda reference: _official_config(tmp_path),
        build_runner=build_runner,
    )


def test_build_mode_writes_auditable_artifacts_without_starting_runner(
    tmp_path: Path,
) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    runners: list[FakeRunner] = []
    work_dir = tmp_path / "run"

    report = execute_overfit_run(
        _project_config(),
        spec,
        manifest_path=manifest,
        pretrained_checkpoint=checkpoint,
        work_dir=work_dir,
        mode="build",
        runtime=_training_runtime(tmp_path, runners),
        checkpoint_verifier=_checkpoint_verifier,
        git_commit_getter=lambda: "abc123",
    )

    assert report["status"] == "pass"
    assert report["mode"] == "build"
    assert report["runner_started"] is False
    assert runners == []
    assert (work_dir / "resolved_config.py").is_file()
    run_manifest = json.loads((work_dir / "run_manifest.json").read_text())
    assert run_manifest["status"] == "build_only"
    assert run_manifest["engineering_only"] is True
    assert run_manifest["git_commit"] == "abc123"
    assert run_manifest["subset_annotation_sha256"] == report[
        "subset_annotation_sha256"
    ]
    assert run_manifest["config_sha256"] == report["config_sha256"]


def test_smoke_mode_runs_one_iteration_and_requires_checkpoint(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    runners: list[FakeRunner] = []
    work_dir = tmp_path / "smoke"

    report = execute_overfit_run(
        _project_config(),
        spec,
        manifest_path=manifest,
        pretrained_checkpoint=checkpoint,
        work_dir=work_dir,
        mode="smoke",
        runtime=_training_runtime(tmp_path, runners),
        checkpoint_verifier=_checkpoint_verifier,
        git_commit_getter=lambda: "abc123",
    )

    assert report["status"] == "pass"
    assert report["runner_started"] is True
    assert report["max_iters"] == 1
    assert report["latest_checkpoint"] == str(
        (work_dir / "iter_1.pth").resolve()
    )
    assert len(runners) == 1
    assert runners[0].train_called is True
    assert runners[0].config["train_cfg"]["max_iters"] == 1
    run_manifest = json.loads((work_dir / "run_manifest.json").read_text())
    assert run_manifest["status"] == "finished"
    assert run_manifest["latest_checkpoint"] == report["latest_checkpoint"]


def test_real_mode_trains_full_splits_and_records_epoch_checkpoint(
    tmp_path: Path,
) -> None:
    train_spec, val_spec = _write_full_splits(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    runners: list[FakeRunner] = []
    work_dir = tmp_path / "real"

    report = execute_full_run(
        _project_config(),
        train_spec,
        validation_spec=val_spec,
        pretrained_checkpoint=checkpoint,
        work_dir=work_dir,
        runtime=_training_runtime(tmp_path, runners),
        checkpoint_verifier=_checkpoint_verifier,
        git_commit_getter=lambda: "abc123",
    )

    expected_checkpoint = (work_dir / "epoch_50.pth").resolve()
    assert report["status"] == "pass"
    assert report["mode"] == "real"
    assert report["runner_started"] is True
    assert report["latest_checkpoint"] == str(expected_checkpoint)
    assert runners[0].config["train_cfg"]["max_epochs"] == 50
    run_manifest = json.loads((work_dir / "run_manifest.json").read_text())
    assert run_manifest["status"] == "finished"
    assert run_manifest["engineering_only"] is True
    assert run_manifest["overfit_gate_passed"] is False
    assert run_manifest["git_commit"] == "abc123"
    assert run_manifest["latest_checkpoint"] == str(expected_checkpoint)


def test_real_mode_resume_accepts_epoch_checkpoint_without_pointer(
    tmp_path: Path,
) -> None:
    train_spec, val_spec = _write_full_splits(tmp_path / "dataset")
    pretrained = tmp_path / "mit_b0.pth"
    pretrained.write_bytes(b"pretrained")
    work_dir = tmp_path / "real"
    work_dir.mkdir()
    existing = work_dir / "epoch_15.pth"
    existing.write_bytes(b"existing checkpoint")
    runners: list[FakeRunner] = []

    report = execute_full_run(
        _project_config(),
        train_spec,
        validation_spec=val_spec,
        pretrained_checkpoint=pretrained,
        work_dir=work_dir,
        resume=True,
        runtime=_training_runtime(tmp_path, runners),
        checkpoint_verifier=_checkpoint_verifier,
        git_commit_getter=lambda: "abc123",
    )

    assert report["resumed_from"] == str(existing.resolve())
    assert runners[0].config["resume"] is True
    assert runners[0].config["load_from"] == str(existing.resolve())


def test_resume_uses_existing_checkpoint_and_mmengine_resume_flag(
    tmp_path: Path,
) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    pretrained = tmp_path / "mit_b0.pth"
    pretrained.write_bytes(b"pretrained")
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    existing = work_dir / "iter_100.pth"
    existing.write_bytes(b"existing checkpoint")
    (work_dir / "last_checkpoint").write_text(str(existing.resolve()))
    runners: list[FakeRunner] = []

    report = execute_overfit_run(
        _project_config(),
        spec,
        manifest_path=manifest,
        pretrained_checkpoint=pretrained,
        work_dir=work_dir,
        mode="overfit",
        resume=True,
        runtime=_training_runtime(tmp_path, runners),
        checkpoint_verifier=_checkpoint_verifier,
        git_commit_getter=lambda: "abc123",
    )

    assert report["resumed_from"] == str(existing.resolve())
    assert runners[0].config["resume"] is True
    assert runners[0].config["load_from"] == str(existing.resolve())


def test_resume_rejects_work_dir_without_checkpoint(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    pretrained = tmp_path / "mit_b0.pth"
    pretrained.write_bytes(b"pretrained")

    with pytest.raises(FileNotFoundError, match="resume checkpoint"):
        execute_overfit_run(
            _project_config(),
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=pretrained,
            work_dir=tmp_path / "empty-run",
            mode="overfit",
            resume=True,
            runtime=_training_runtime(tmp_path, []),
            checkpoint_verifier=_checkpoint_verifier,
            git_commit_getter=lambda: "abc123",
        )


def test_non_resume_run_refuses_existing_checkpoint(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    pretrained = tmp_path / "mit_b0.pth"
    pretrained.write_bytes(b"pretrained")
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    (work_dir / "iter_100.pth").write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="already contains checkpoints"):
        execute_overfit_run(
            _project_config(),
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=pretrained,
            work_dir=work_dir,
            mode="overfit",
            runtime=_training_runtime(tmp_path, []),
            checkpoint_verifier=_checkpoint_verifier,
            git_commit_getter=lambda: "abc123",
        )


def test_runner_failure_is_recorded_before_error_is_raised(tmp_path: Path) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    pretrained = tmp_path / "mit_b0.pth"
    pretrained.write_bytes(b"pretrained")
    work_dir = tmp_path / "run"

    with pytest.raises(RuntimeError, match="training failed"):
        execute_overfit_run(
            _project_config(),
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=pretrained,
            work_dir=work_dir,
            mode="smoke",
            runtime=_training_runtime(tmp_path, [], fail=True),
            checkpoint_verifier=_checkpoint_verifier,
            git_commit_getter=lambda: "abc123",
        )

    run_manifest = json.loads((work_dir / "run_manifest.json").read_text())
    assert run_manifest["status"] == "failed"
    assert run_manifest["failure_type"] == "RuntimeError"
    assert run_manifest["failure_reason"] == "training failed"


def test_runner_construction_failure_is_recorded_before_error_is_raised(
    tmp_path: Path,
) -> None:
    spec, manifest = _write_subset(tmp_path / "dataset")
    pretrained = tmp_path / "mit_b0.pth"
    pretrained.write_bytes(b"pretrained")
    work_dir = tmp_path / "run"

    def fail_to_build(config: Any) -> FakeRunner:
        raise ImportError("cannot import name 'packaging' from 'pkg_resources'")

    runtime = TrainingRuntime(
        load_config=lambda reference: _official_config(tmp_path),
        build_runner=fail_to_build,
    )
    with pytest.raises(ImportError, match="cannot import name 'packaging'"):
        execute_overfit_run(
            _project_config(),
            spec,
            manifest_path=manifest,
            pretrained_checkpoint=pretrained,
            work_dir=work_dir,
            mode="smoke",
            runtime=runtime,
            checkpoint_verifier=_checkpoint_verifier,
            git_commit_getter=lambda: "abc123",
        )

    run_manifest = json.loads((work_dir / "run_manifest.json").read_text())
    assert run_manifest["status"] == "failed"
    assert run_manifest["failure_type"] == "ImportError"
    assert "cannot import name 'packaging'" in run_manifest["failure_reason"]
