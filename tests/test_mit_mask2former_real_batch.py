"""Tests for the real-CP1 MiT-Mask2Former loss/backward gate."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest  # type: ignore[reportMissingImports]
import torch
import yaml

from scripts.check_mit_mask2former_real_batch import main
from src.models.mit_mask2former.contracts import ROAD_DAMAGE_CLASSES
from src.models.mit_mask2former.dataset import InstanceDatasetSpec
from src.models.mit_mask2former.real_batch_fixture import (
    RealBatchRuntime,
    run_real_batch_fixture,
)


class FakeConfig(dict):
    def __init__(self, model: dict[str, object], filename: str) -> None:
        super().__init__(model=model)
        self.filename = filename


def _official_config(filename: str) -> FakeConfig:
    return FakeConfig(
        model={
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
        filename=filename,
    )


def _write_coco_fixture(root: Path) -> InstanceDatasetSpec:
    image_dir = root / "train" / "images"
    image_dir.mkdir(parents=True)
    (image_dir / "sample.jpg").write_bytes(b"image fixture")
    coco = {
        "images": [
            {"id": 42, "file_name": "sample.jpg", "width": 64, "height": 64}
        ],
        "annotations": [
            {
                "id": 7,
                "image_id": 42,
                "category_id": 100,
                "bbox": [1, 1, 4, 4],
                "area": 16,
                "iscrowd": 0,
                "segmentation": [[1, 1, 5, 1, 5, 5, 1, 5]],
            }
        ],
        "categories": [
            {"id": 100 + index, "name": name}
            for index, name in enumerate(ROAD_DAMAGE_CLASSES)
        ],
    }
    (root / "train" / "annotations.json").write_text(
        json.dumps(coco),
        encoding="utf-8",
    )
    return InstanceDatasetSpec(
        name="real-batch-fixture",
        data_root=root,
        ann_file="train/annotations.json",
        image_prefix="train/images",
    )


class FakeMasks:
    def __init__(self, height: int = 64, width: int = 64) -> None:
        values = np.zeros((1, height, width), dtype=np.uint8)
        values[:, 1:5, 1:5] = 1
        self._values = values

    def to_ndarray(self) -> np.ndarray:
        return self._values.copy()


class FakeSample:
    def __init__(self, image_id: int = 42) -> None:
        self.metainfo = {"img_id": image_id, "img_path": "sample.jpg"}
        self.gt_instances = SimpleNamespace(
            labels=torch.tensor([0]),
            masks=FakeMasks(),
        )


class FakeDataset:
    metainfo = {"classes": ROAD_DAMAGE_CLASSES}

    def __init__(self, image_id: int = 42) -> None:
        self.batch = {
            "inputs": [torch.zeros((3, 64, 64), dtype=torch.uint8)],
            "data_samples": [FakeSample(image_id)],
        }


class FakeBranch(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))


class FakeModel(torch.nn.Module):
    def __init__(self, *, nonfinite: bool = False) -> None:
        super().__init__()
        self.backbone = FakeBranch(2.0)
        self.panoptic_head = FakeBranch(3.0)
        self.nonfinite = nonfinite
        self.init_called = False
        self.preprocess_training: bool | None = None

    def init_weights(self) -> None:
        self.init_called = True

    def data_preprocessor(
        self,
        batch: dict[str, object],
        training: bool,
    ) -> dict[str, object]:
        self.preprocess_training = training
        inputs = torch.stack(cast(list[torch.Tensor], batch["inputs"]))
        return {"inputs": inputs, "data_samples": batch["data_samples"]}

    def loss(self, inputs: torch.Tensor, data_samples: list[FakeSample]):
        assert tuple(inputs.shape) == (1, 3, 64, 64)
        assert data_samples[0].metainfo["img_id"] == 42
        if self.nonfinite:
            return {"loss_mask": torch.tensor(float("nan"), requires_grad=True)}
        return {
            "loss_backbone": self.backbone.weight.square(),
            "loss_head": self.panoptic_head.weight.square(),
        }


class WrongShapeModel(FakeModel):
    def data_preprocessor(
        self,
        batch: dict[str, object],
        training: bool,
    ) -> dict[str, object]:
        processed = super().data_preprocessor(batch, training)
        inputs = cast(torch.Tensor, processed["inputs"])
        return {
            **processed,
            "inputs": inputs[:, :, :32, :32],
        }


def _runtime(
    tmp_path: Path,
    *,
    model: FakeModel | None = None,
    image_id: int = 42,
) -> tuple[RealBatchRuntime, FakeModel, list[dict[str, object]]]:
    source = tmp_path / "official.py"
    source.write_text("# official config fixture\n", encoding="utf-8")
    resolved_model = model or FakeModel()
    dataset_configs: list[dict[str, object]] = []

    def build_dataset(config: dict[str, object]) -> FakeDataset:
        dataset_configs.append(config)
        return FakeDataset(image_id)

    runtime = RealBatchRuntime(
        torch=torch,
        register_modules=lambda: None,
        load_config=lambda reference: _official_config(str(source)),
        build_model=lambda config: resolved_model,
        build_dataset=build_dataset,
        build_dataloader=lambda config: [
            cast(FakeDataset, config["dataset"]).batch
        ],
    )
    return runtime, resolved_model, dataset_configs


def test_real_batch_gate_runs_training_preprocessor_and_backward(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, model, dataset_configs = _runtime(tmp_path)

    report = run_real_batch_fixture(
        spec,
        runtime=runtime,
        device="cpu",
        image_size=64,
    )

    assert report["status"] == "pass"
    assert report["engineering_only"] is True
    assert report["optimizer_created"] is False
    assert report["optimizer_step"] is False
    assert report["total_loss"] == 13.0
    assert report["losses"] == {"loss_backbone": 4.0, "loss_head": 9.0}
    assert report["gradient_groups"] == {"backbone": 1, "panoptic_head": 1}
    assert report["finite_gradients"] is True
    assert report["peak_vram_mib"] is None
    batch = cast(dict[str, object], report["batch"])
    assert batch == {
        "image_id": 42,
        "raw_input_shape": [3, 64, 64],
        "processed_input_shape": [1, 3, 64, 64],
        "processed_mask_shape": [1, 64, 64],
        "instances": 1,
        "labels": [0],
        "mask_areas": [16],
        "training_preprocessor": True,
    }
    assert model.init_called is True
    assert model.preprocess_training is True
    assert model.backbone.weight.item() == 2.0
    assert model.panoptic_head.weight.item() == 3.0
    assert dataset_configs[0]["pipeline"][2] == {  # type: ignore[index]
        "type": "Resize",
        "scale": (64, 64),
        "keep_ratio": True,
    }


def test_real_batch_gate_rejects_nonfinite_real_loss(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, _, _ = _runtime(tmp_path, model=FakeModel(nonfinite=True))

    with pytest.raises(RuntimeError, match="non-finite loss"):
        run_real_batch_fixture(
            spec,
            runtime=runtime,
            device="cpu",
            image_size=64,
        )


def test_real_batch_gate_rejects_dataloader_sample_mismatch(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, _, _ = _runtime(tmp_path, image_id=99)

    with pytest.raises(RuntimeError, match="selected COCO image"):
        run_real_batch_fixture(
            spec,
            runtime=runtime,
            device="cpu",
            image_size=64,
        )


def test_real_batch_gate_rejects_invalid_image_size(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, _, _ = _runtime(tmp_path)

    with pytest.raises(ValueError, match="at least 64 and divisible by 32"):
        run_real_batch_fixture(
            spec,
            runtime=runtime,
            device="cpu",
            image_size=100,
        )


def test_real_batch_gate_rejects_unavailable_cuda(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, _, _ = _runtime(tmp_path)
    unavailable_torch = SimpleNamespace(
        device=torch.device,
        cuda=SimpleNamespace(is_available=lambda: False),
    )

    with pytest.raises(RuntimeError, match="CUDA device requested but unavailable"):
        run_real_batch_fixture(
            spec,
            runtime=replace(runtime, torch=unavailable_torch),
            device="cuda:0",
            image_size=64,
        )


def test_real_batch_gate_rejects_empty_dataloader(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, _, _ = _runtime(tmp_path)

    with pytest.raises(RuntimeError, match="no annotated real batch"):
        run_real_batch_fixture(
            spec,
            runtime=replace(runtime, build_dataloader=lambda config: []),
            device="cpu",
            image_size=64,
        )


def test_real_batch_gate_rejects_silent_training_size_drift(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    runtime, _, _ = _runtime(tmp_path, model=WrongShapeModel())

    with pytest.raises(RuntimeError, match="processed input shape"):
        run_real_batch_fixture(
            spec,
            runtime=runtime,
            device="cpu",
            image_size=64,
        )


def test_real_batch_cli_writes_report_and_returns_success(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "report.json"
    candidate_classes = ("Pothole", "Manhole", "Alligator Crack", "Patch")
    candidate_config = tmp_path / "candidate.yaml"
    candidate_config.write_text(
        yaml.safe_dump(
            {"classes": dict(enumerate(candidate_classes))},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    observed: dict[str, object] = {}
    report = {
        "status": "pass",
        "batch": {"image_id": 42},
        "losses": {"loss_mask": 1.0},
        "gradient_groups": {"backbone": 1, "panoptic_head": 1},
    }

    def runner(spec: InstanceDatasetSpec, **kwargs: object) -> dict[str, object]:
        observed.update(spec=spec, **kwargs)
        return report

    exit_code = main(
        [
            "--config",
            str(candidate_config),
            "--data-root",
            str(tmp_path),
            "--device",
            "cuda:0",
            "--image-size",
            "640",
            "--output",
            str(output),
        ],
        runner=runner,
    )

    assert exit_code == 0
    assert observed["device"] == "cuda:0"
    assert observed["image_size"] == 640
    assert cast(InstanceDatasetSpec, observed["spec"]).classes == candidate_classes
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert "[OK] Real CP1 MiT-Mask2Former batch gate passed" in capsys.readouterr().out


def test_real_batch_cli_reports_failure(capsys) -> None:
    def runner(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("real batch failed")

    assert main([], runner=runner) == 2
    assert capsys.readouterr().err == "ERROR: RuntimeError: real batch failed\n"
