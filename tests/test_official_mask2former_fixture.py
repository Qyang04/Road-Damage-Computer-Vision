"""Tests for the untouched official MMDetection Mask2Former fixture gate."""

from __future__ import annotations

import json
from collections.abc import MutableMapping
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]
import torch

from scripts.check_official_mask2former_fixture import main
from src.models.mit_mask2former.official_fixture import (
    OFFICIAL_MASK2FORMER_CONFIG,
    FixtureRuntime,
    prepare_official_model_config,
    run_official_mask2former_fixture,
)


class FakeConfig(dict):
    """Minimum MMEngine Config-shaped value used by unit tests."""

    def __init__(self, model: dict[str, object], filename: str) -> None:
        super().__init__(model=model)
        self.filename = filename
        self.pretty_text = json.dumps({"model": model}, sort_keys=True)


def _official_config(filename: str = "official.py") -> FakeConfig:
    return FakeConfig(
        model={
            "type": "Mask2Former",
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
                "num_things_classes": 80,
                "num_stuff_classes": 0,
                "num_queries": 100,
            },
            "panoptic_fusion_head": {
                "type": "MaskFormerFusionHead",
                "num_things_classes": 80,
                "num_stuff_classes": 0,
            },
        },
        filename=filename,
    )


def test_prepare_official_config_preserves_architecture_and_input() -> None:
    config = _official_config()

    model_config, evidence = prepare_official_model_config(config)

    assert config["model"]["backbone"]["init_cfg"] == {
        "type": "Pretrained",
        "checkpoint": "torchvision://resnet50",
    }
    assert model_config["backbone"]["init_cfg"] is None
    assert evidence == {
        "model_type": "Mask2Former",
        "backbone_type": "ResNet",
        "backbone_depth": 50,
        "num_things_classes": 80,
        "num_stuff_classes": 0,
        "num_queries": 100,
        "external_pretrained_init_disabled": True,
    }


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("type",), "MaskRCNN", "model type"),
        (("backbone", "depth"), 101, "ResNet-50"),
        (("panoptic_head", "num_things_classes"), 10, "80 thing classes"),
        (("panoptic_head", "num_stuff_classes"), 53, "zero stuff classes"),
        (("panoptic_head", "num_queries"), 50, "100 queries"),
    ],
)
def test_prepare_official_config_rejects_unexpected_reference(
    path: tuple[str, ...],
    value: object,
    message: str,
) -> None:
    config = _official_config()
    target = config["model"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    with pytest.raises(ValueError, match=message):
        prepare_official_model_config(config)


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.init_called = False
        self.preprocess_training: bool | None = None

    def init_weights(self) -> None:
        self.init_called = True

    def data_preprocessor(self, data: dict[str, object], training: bool) -> dict[str, object]:
        self.preprocess_training = training
        return data

    def loss(self, inputs: torch.Tensor, data_samples: list[object]):
        assert tuple(inputs.shape) == (1, 3, 128, 128)
        assert len(data_samples) == 1
        return {
            "loss_cls": self.weight.square(),
            "loss_mask": [self.weight.abs()],
        }


class CudaCallRecorder:
    """CUDA-shaped test double that enforces allocator initialization order."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def init(self) -> None:
        self.calls.append("init")

    def manual_seed_all(self, seed: int) -> None:
        assert seed == 42
        self.calls.append("manual_seed_all")

    def reset_peak_memory_stats(self, device: object) -> None:
        if "init" not in self.calls:
            raise RuntimeError("Invalid device argument 0: did you call init?")
        self.calls.append("reset_peak_memory_stats")

    def synchronize(self, device: object) -> None:
        self.calls.append("synchronize")

    def max_memory_allocated(self, device: object) -> int:
        self.calls.append("max_memory_allocated")
        return 2 * 1024**2


class TorchCudaProxy:
    """Use real CPU tensors while exercising the fixture's CUDA control flow."""

    def __init__(self) -> None:
        self.cuda = CudaCallRecorder()

    def device(self, name: str) -> torch.device:
        assert name == "cuda:0"
        return torch.device("cpu")

    def manual_seed(self, seed: int) -> torch.Generator:
        return torch.manual_seed(seed)

    def is_tensor(self, value: object) -> bool:
        return torch.is_tensor(value)

    def isfinite(self, value: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(value)


def test_official_fixture_builds_offline_and_backpropagates(tmp_path: Path) -> None:
    source = tmp_path / "mask2former_r50.py"
    source.write_bytes(b"# official config fixture\n")
    config = _official_config(str(source))
    model = FakeModel()
    registrations: list[bool] = []
    loaded_references: list[str] = []
    built_configs: list[MutableMapping[str, object]] = []

    def load_config(reference: str) -> FakeConfig:
        loaded_references.append(reference)
        return config

    def build_model(model_config: MutableMapping[str, object]) -> FakeModel:
        built_configs.append(model_config)
        return model

    def make_inputs(**kwargs: object) -> dict[str, object]:
        assert kwargs == {
            "batch_size": 1,
            "image_shapes": [(3, 128, 128)],
            "num_items": [2],
            "num_classes": 80,
            "with_mask": True,
            "device": "cpu",
        }
        return {
            "inputs": torch.zeros((1, 3, 128, 128)),
            "data_samples": [object()],
        }

    runtime = FixtureRuntime(
        torch=torch,
        load_config=load_config,
        build_model=build_model,
        make_inputs=make_inputs,
        register_modules=lambda: registrations.append(True),
    )

    report = run_official_mask2former_fixture(
        runtime=runtime,
        device="cpu",
        image_size=128,
    )

    assert report["status"] == "pass"
    config_report = report["config"]
    assert isinstance(config_report, dict)
    assert config_report["reference"] == OFFICIAL_MASK2FORMER_CONFIG
    assert config_report["source_sha256"] == (
        "8a6fbaeccde4045c89f7ea6638f57535f35d638ff1ffd355e42464bb4fb967d5"
    )
    assert len(str(config_report["resolved_sha256"])) == 64
    assert report["fixture"] == {
        "device": "cpu",
        "image_size": [128, 128],
        "instances": 2,
    }
    assert report["losses"] == {"loss_cls": 4.0, "loss_mask[0]": 2.0}
    assert report["total_loss"] == 6.0
    assert report["finite_gradients"] is True
    assert report["gradient_tensors"] == 1
    assert report["peak_vram_mib"] is None
    assert registrations == [True]
    assert loaded_references == [OFFICIAL_MASK2FORMER_CONFIG]
    assert model.init_called is True
    assert model.preprocess_training is False
    built_backbone = built_configs[0]["backbone"]
    assert isinstance(built_backbone, dict)
    assert built_backbone["init_cfg"] is None


def test_cuda_fixture_initializes_allocator_before_reset(tmp_path: Path) -> None:
    source = tmp_path / "mask2former_r50.py"
    source.write_bytes(b"# official config fixture\n")
    torch_proxy = TorchCudaProxy()

    runtime = FixtureRuntime(
        torch=torch_proxy,
        load_config=lambda reference: _official_config(str(source)),
        build_model=lambda config: FakeModel(),
        make_inputs=lambda **kwargs: {
            "inputs": torch.zeros((1, 3, 128, 128)),
            "data_samples": [object()],
        },
        register_modules=lambda: None,
    )

    report = run_official_mask2former_fixture(runtime=runtime)

    assert report["status"] == "pass"
    assert report["peak_vram_mib"] == 2.0
    assert torch_proxy.cuda.calls == [
        "init",
        "manual_seed_all",
        "reset_peak_memory_stats",
        "synchronize",
        "max_memory_allocated",
    ]


def test_fixture_cli_prints_json_and_returns_success(capsys) -> None:
    report = {
        "schema_version": "1.0",
        "status": "pass",
        "config": {},
        "fixture": {},
        "losses": {},
    }

    exit_code = main(
        ["--json", "--device", "cuda:0", "--image-size", "128"],
        runner=lambda **kwargs: report,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == report
    assert captured.err == ""


def test_fixture_cli_reports_runner_failure_without_traceback(capsys) -> None:
    def failed_runner(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("fixture failed")

    exit_code = main([], runner=failed_runner)

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert captured.err == "ERROR: RuntimeError: fixture failed\n"


def test_fixture_cli_human_output_summarizes_evidence(capsys) -> None:
    report = {
        "status": "pass",
        "config": {"reference": OFFICIAL_MASK2FORMER_CONFIG},
        "fixture": {"device": "cuda:0"},
        "losses": {"loss_cls": 1.0},
        "total_loss": 1.0,
        "gradient_tensors": 2,
        "peak_vram_mib": 512.0,
    }

    exit_code = main([], runner=lambda **kwargs: report)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "total_loss=1.0 gradient_tensors=2 peak_vram_mib=512.0" in captured.out
    assert "[OK] Official MMDetection Mask2Former fixture passed" in captured.out


def test_fixture_rejects_size_that_cannot_follow_backbone_strides() -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        run_official_mask2former_fixture(device="cpu", image_size=100)


def test_dedicated_requirements_lock_keeps_verified_stack_separate() -> None:
    requirements = Path("requirements-mit-mask2former.txt").read_text(
        encoding="utf-8"
    )

    assert "--extra-index-url https://download.pytorch.org/whl/cu121" in requirements
    assert "--find-links https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html" in requirements
    assert "--only-binary=mmcv" in requirements
    for pin in (
        "torch==2.1.0+cu121",
        "torchvision==0.16.0+cu121",
        "setuptools==69.5.1",
        "ftfy==6.3.1",
        "regex==2024.5.15",
        "wcwidth==0.8.2",
        "mmcv==2.1.0",
        "mmengine==0.10.4",
        "mmdet==3.3.0",
        "mmsegmentation==1.2.2",
        "numpy==1.26.4",
        "pytest==8.2.2",
    ):
        assert pin in requirements
    assert "ftfy==6.2.3" not in requirements
    assert "torch==2.3.0" not in requirements
    assert "-r requirements.txt" not in requirements
    assert "openmim" not in requirements.casefold()
