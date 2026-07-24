"""Tests for the largest-image Mask2Former validation-memory gate."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest  # type: ignore[reportMissingImports]
import yaml

from scripts.check_mit_mask2former_validation_memory import main
from src.models.mit_mask2former.contracts import class_names_from_config
from src.models.mit_mask2former.dataset import InstanceDatasetSpec
from src.models.mit_mask2former.validation_memory import (
    ValidationMemoryRuntime,
    build_validation_memory_config,
    execute_validation_memory_gate,
)


GIB = 1024**3


class FakeConfig(dict[str, Any]):
    def __init__(self, model: dict[str, Any], filename: Path) -> None:
        super().__init__(model=model)
        self.filename = str(filename)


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


def _write_splits(
    root: Path,
) -> tuple[InstanceDatasetSpec, InstanceDatasetSpec]:
    classes = class_names_from_config(_project_config())
    categories = [
        {"id": index, "name": name}
        for index, name in enumerate(classes)
    ]
    specs = []
    for split in ("train", "val"):
        image_dir = root / split / "images"
        image_dir.mkdir(parents=True)
        images = [
            {
                "id": 1,
                "file_name": f"{split}_small.jpg",
                "width": 640,
                "height": 360,
            },
            {
                "id": 3220 if split == "val" else 2,
                "file_name": f"{split}_large.jpg",
                "width": 4000 if split == "val" else 640,
                "height": 3000 if split == "val" else 640,
            },
        ]
        for image in images:
            (image_dir / str(image["file_name"])).write_bytes(b"image")
        annotated_images = images[1:] if split == "val" else images
        annotations = [
            {
                "id": 100 + index,
                "image_id": image["id"],
                "category_id": index,
                "bbox": [10, 10, 40, 40],
                "area": 1600,
                "iscrowd": 0,
                "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]],
            }
            for index, image in enumerate(annotated_images)
        ]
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
                classes=classes,
            )
        )
    return specs[0], specs[1]


def _project_config() -> dict[str, Any]:
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def _checkpoint_verifier(path: Path) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "sha256": "verified-checkpoint-sha",
        "bytes": path.stat().st_size,
    }


class FakeCuda:
    def __init__(self, *, peak_bytes: int = 12 * GIB) -> None:
        self.peak_bytes = peak_bytes
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def init(self) -> None:
        self.calls.append("init")

    def reset_peak_memory_stats(self, device: object) -> None:
        self.calls.append("reset_peak_memory_stats")

    def synchronize(self, device: object) -> None:
        self.calls.append("synchronize")

    def max_memory_allocated(self, device: object) -> int:
        self.calls.append("max_memory_allocated")
        return self.peak_bytes

    def get_device_properties(self, device: object) -> object:
        self.calls.append("get_device_properties")
        return SimpleNamespace(total_memory=22 * GIB, name="NVIDIA L4")


class FakeTorch:
    def __init__(self, cuda: FakeCuda) -> None:
        self.cuda = cuda

    @staticmethod
    def device(value: str) -> str:
        return value


class FakeRunner:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.val_called = False

    def val(self) -> dict[str, float]:
        self.val_called = True
        return {"coco/segm_mAP": 0.0}


def _runtime(
    tmp_path: Path,
    *,
    peak_bytes: int = 12 * GIB,
) -> tuple[ValidationMemoryRuntime, list[FakeRunner], FakeCuda]:
    runners: list[FakeRunner] = []
    cuda = FakeCuda(peak_bytes=peak_bytes)

    def build_runner(config: Any) -> FakeRunner:
        runner = FakeRunner(config)
        runners.append(runner)
        return runner

    return (
        ValidationMemoryRuntime(
            torch=FakeTorch(cuda),
            load_config=lambda reference: _official_config(tmp_path),
            build_runner=build_runner,
        ),
        runners,
        cuda,
    )


def test_memory_config_targets_4000x3000_image_with_validation_fp16(
    tmp_path: Path,
) -> None:
    train_spec, val_spec = _write_splits(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")

    config, evidence = build_validation_memory_config(
        _official_config(tmp_path),
        _project_config(),
        train_spec,
        validation_spec=val_spec,
        image_id=3220,
        pretrained_checkpoint=checkpoint,
        work_dir=tmp_path / "gate",
        checkpoint_verifier=_checkpoint_verifier,
    )

    assert config["val_cfg"] == {"type": "ValLoop", "fp16": True}
    assert config["val_dataloader"]["dataset"]["indices"] == [1]
    assert config["train_dataloader"] is None
    assert config["train_cfg"] is None
    assert config["optim_wrapper"] is None
    assert "checkpoint" not in config["default_hooks"]
    assert evidence["image_id"] == 3220
    assert evidence["original_shape"] == [3000, 4000]
    assert evidence["pixel_count"] == 12_000_000
    assert evidence["query_count"] == 100
    assert evidence["estimated_fp32_query_masks_gib"] == 4.47
    assert evidence["estimated_fp16_query_masks_gib"] == 2.24
    assert evidence["training_amp_enabled"] is False
    assert evidence["validation_fp16_enabled"] is True


def test_memory_gate_runs_validation_and_requires_ten_percent_headroom(
    tmp_path: Path,
) -> None:
    train_spec, val_spec = _write_splits(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    runtime, runners, cuda = _runtime(tmp_path)

    report = execute_validation_memory_gate(
        _project_config(),
        train_spec,
        validation_spec=val_spec,
        image_id=3220,
        pretrained_checkpoint=checkpoint,
        work_dir=tmp_path / "gate",
        runtime=runtime,
        checkpoint_verifier=_checkpoint_verifier,
    )

    assert report["status"] == "pass"
    assert report["peak_vram_mib"] == 12288.0
    assert report["total_vram_mib"] == 22528.0
    assert report["vram_headroom_percent"] == 45.45
    assert report["required_headroom_percent"] == 10.0
    assert report["metrics"] == {"coco/segm_mAP": 0.0}
    assert runners[0].val_called is True
    assert cuda.calls == [
        "init",
        "reset_peak_memory_stats",
        "synchronize",
        "max_memory_allocated",
        "get_device_properties",
    ]


def test_memory_gate_rejects_fp16_peak_without_required_headroom(
    tmp_path: Path,
) -> None:
    train_spec, val_spec = _write_splits(tmp_path / "dataset")
    checkpoint = tmp_path / "mit_b0.pth"
    checkpoint.write_bytes(b"pretrained")
    runtime, _, _ = _runtime(tmp_path, peak_bytes=21 * GIB)

    with pytest.raises(RuntimeError, match="10.0% VRAM headroom"):
        execute_validation_memory_gate(
            _project_config(),
            train_spec,
            validation_spec=val_spec,
            image_id=3220,
            pretrained_checkpoint=checkpoint,
            work_dir=tmp_path / "gate",
            runtime=runtime,
            checkpoint_verifier=_checkpoint_verifier,
        )


def test_validation_memory_cli_maps_stage_b_arguments_and_writes_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "classes": dict(
                    enumerate(class_names_from_config(_project_config()))
                )
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    output = tmp_path / "report.json"
    observed: dict[str, object] = {}

    def runner(
        project_config: dict[str, object],
        train_spec: InstanceDatasetSpec,
        **kwargs: object,
    ) -> dict[str, object]:
        observed.update(
            project_config=project_config,
            train_spec=train_spec,
            **kwargs,
        )
        return {
            "status": "pass",
            "image_id": 3220,
            "validation_fp16_enabled": True,
            "peak_vram_mib": 12000.0,
            "vram_headroom_percent": 46.0,
        }

    exit_code = main(
        [
            "--config",
            str(config),
            "--data-root",
            str(tmp_path / "data"),
            "--dataset-name",
            "stage-b-six-class-full-v1",
            "--image-id",
            "3220",
            "--checkpoint",
            str(tmp_path / "mit_b0.pth"),
            "--work-dir",
            str(tmp_path / "gate"),
            "--output",
            str(output),
        ],
        runner=runner,
    )

    assert exit_code == 0
    assert observed["image_id"] == 3220
    assert observed["device"] == 0
    assert observed["train_spec"].ann_file == "train/annotations.json"  # type: ignore[union-attr]
    assert observed["validation_spec"].ann_file == "val/annotations.json"  # type: ignore[union-attr]
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "pass"
    assert "[OK] Validation-memory gate passed" in capsys.readouterr().out
