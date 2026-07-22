"""Tests for the plain MiT-B0 Mask2Former integration gate."""

from __future__ import annotations

import copy
import json
from collections.abc import MutableMapping
from pathlib import Path

import pytest  # type: ignore[reportMissingImports]
import torch

from scripts.check_mit_mask2former_fixture import main
from src.models.mit_mask2former.config import (
    prepare_mit_b0_mask2former_config,
)
from src.models.mit_mask2former.hybrid_fixture import (
    run_mit_b0_mask2former_fixture,
)
from src.models.mit_mask2former.official_fixture import (
    OFFICIAL_MASK2FORMER_CONFIG,
    FixtureRuntime,
)


class FakeConfig(dict):
    """Minimum MMEngine Config-shaped official reference."""

    def __init__(self, model: dict[str, object], filename: str) -> None:
        super().__init__(model=model)
        self.filename = filename
        self.pretty_text = json.dumps({"model": model}, sort_keys=True)


def _official_config(filename: str = "official.py") -> FakeConfig:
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


def test_prepare_mit_config_changes_only_locked_hybrid_contract() -> None:
    config = _official_config()
    original = copy.deepcopy(config)

    model_config, evidence = prepare_mit_b0_mask2former_config(
        config,
        training_image_size=640,
    )

    assert config == original
    assert model_config["data_preprocessor"]["batch_augments"][0]["size"] == (
        640,
        640,
    )
    assert model_config["backbone"] == {
        "type": "MiTB0Backbone",
        "init_cfg": None,
        "with_cp": False,
    }
    head = model_config["panoptic_head"]
    assert isinstance(head, dict)
    assert head["in_channels"] == [32, 64, 160, 256]
    assert head["strides"] == [4, 8, 16, 32]
    assert head["feat_channels"] == 256
    assert head["out_channels"] == 256
    assert head["num_things_classes"] == 10
    assert head["num_stuff_classes"] == 0
    assert head["num_queries"] == 100
    assert head["num_transformer_feat_level"] == 3
    assert head["pixel_decoder"] == {
        "type": "MSDeformAttnPixelDecoder",
        "num_outs": 3,
    }
    assert head["loss_cls"] == {"class_weight": [1.0] * 10 + [0.1]}
    fusion_head = model_config["panoptic_fusion_head"]
    assert isinstance(fusion_head, dict)
    assert fusion_head["num_things_classes"] == 10
    assert fusion_head["num_stuff_classes"] == 0
    assert "topology_head" not in model_config
    assert evidence == {
        "model_type": "Mask2Former",
        "backbone_type": "MiTB0Backbone",
        "backbone_output_channels": [32, 64, 160, 256],
        "backbone_output_strides": [4, 8, 16, 32],
        "num_things_classes": 10,
        "num_stuff_classes": 0,
        "num_queries": 100,
        "pixel_decoder_type": "MSDeformAttnPixelDecoder",
        "num_transformer_feat_level": 3,
        "topology_loss_enabled": False,
        "external_pretrained_init_disabled": True,
    }


def test_prepare_mit_config_uses_verified_dataset_class_count() -> None:
    model_config, evidence = prepare_mit_b0_mask2former_config(
        _official_config(),
        num_things_classes=3,
    )

    head = model_config["panoptic_head"]
    fusion_head = model_config["panoptic_fusion_head"]
    assert head["num_things_classes"] == 3
    assert head["loss_cls"]["class_weight"] == [1.0] * 3 + [0.1]
    assert fusion_head["num_things_classes"] == 3
    assert evidence["num_things_classes"] == 3


def test_prepare_mit_config_rejects_unexpected_official_batch_padding() -> None:
    config = _official_config()
    config["model"]["data_preprocessor"]["batch_augments"][0]["size"] = (
        800,
        800,
    )

    with pytest.raises(ValueError, match="official batch fixed size"):
        prepare_mit_b0_mask2former_config(config)


def test_prepare_mit_config_rejects_invalid_training_image_size() -> None:
    with pytest.raises(ValueError, match="at least 64 and divisible by 32"):
        prepare_mit_b0_mask2former_config(
            _official_config(),
            training_image_size=100,
        )


def test_prepare_mit_config_can_wire_a_gated_pretrained_backbone() -> None:
    model_config, evidence = prepare_mit_b0_mask2former_config(
        _official_config(),
        pretrained_checkpoint="pretrained/mit_b0_20220624-7e0fe6dd.pth",
    )

    assert model_config["backbone"]["init_cfg"] == {
        "type": "Pretrained",
        "checkpoint": "pretrained/mit_b0_20220624-7e0fe6dd.pth",
    }
    assert evidence["external_pretrained_init_disabled"] is False
    assert evidence["pretrained_checkpoint"] == (
        "pretrained/mit_b0_20220624-7e0fe6dd.pth"
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("in_channels", [64, 128, 256, 512], "official input channels"),
        ("strides", [4, 8, 16, 64], "official feature strides"),
        ("num_transformer_feat_level", 4, "three transformer feature levels"),
        ("pixel_decoder", {"type": "FPN"}, "official pixel decoder"),
    ],
)
def test_prepare_mit_config_rejects_unexpected_official_pixel_contract(
    field: str,
    value: object,
    message: str,
) -> None:
    config = _official_config()
    config["model"]["panoptic_head"][field] = value

    with pytest.raises(ValueError, match=message):
        prepare_mit_b0_mask2former_config(config)


def test_prepare_mit_config_rejects_topology_head_in_plain_baseline() -> None:
    config = _official_config()
    config["model"]["topology_head"] = {"type": "TopologyHead"}

    with pytest.raises(ValueError, match="must not contain a topology head"):
        prepare_mit_b0_mask2former_config(config)


class FakeBranch(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))


class FakeHybridModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = FakeBranch(2.0)
        self.panoptic_head = FakeBranch(3.0)
        self.init_called = False
        self.preprocess_training: bool | None = None

    def init_weights(self) -> None:
        self.init_called = True

    def data_preprocessor(
        self,
        data: dict[str, object],
        training: bool,
    ) -> dict[str, object]:
        self.preprocess_training = training
        return data

    def loss(self, inputs: torch.Tensor, data_samples: list[object]):
        assert tuple(inputs.shape) == (1, 3, 128, 160)
        assert len(data_samples) == 1
        return {
            "loss_backbone": self.backbone.weight.square(),
            "loss_head": self.panoptic_head.weight.square(),
        }


def test_hybrid_fixture_builds_ten_class_model_and_backpropagates(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mask2former_r50.py"
    source.write_bytes(b"# official config fixture\n")
    config = _official_config(str(source))
    model = FakeHybridModel()
    registrations: list[bool] = []
    built_configs: list[MutableMapping[str, object]] = []

    def build_model(model_config: MutableMapping[str, object]) -> FakeHybridModel:
        built_configs.append(model_config)
        return model

    def make_inputs(**kwargs: object) -> dict[str, object]:
        assert kwargs == {
            "batch_size": 1,
            "image_shapes": [(3, 128, 160)],
            "num_items": [2],
            "num_classes": 10,
            "with_mask": True,
            "device": "cpu",
        }
        return {
            "inputs": torch.zeros((1, 3, 128, 160)),
            "data_samples": [object()],
        }

    runtime = FixtureRuntime(
        torch=torch,
        load_config=lambda reference: config,
        build_model=build_model,
        make_inputs=make_inputs,
        register_modules=lambda: registrations.append(True),
    )

    report = run_mit_b0_mask2former_fixture(
        runtime=runtime,
        device="cpu",
        image_height=128,
        image_width=160,
    )

    assert report["status"] == "pass"
    config_report = report["config"]
    assert isinstance(config_report, dict)
    assert config_report["reference"] == OFFICIAL_MASK2FORMER_CONFIG
    architecture = config_report["architecture"]
    assert isinstance(architecture, dict)
    assert architecture["backbone_type"] == "MiTB0Backbone"
    assert report["fixture"] == {
        "device": "cpu",
        "image_size": [128, 160],
        "instances": 2,
        "num_classes": 10,
    }
    assert report["losses"] == {"loss_backbone": 4.0, "loss_head": 9.0}
    assert report["total_loss"] == 13.0
    assert report["finite_gradients"] is True
    assert report["gradient_tensors"] == 2
    assert report["gradient_groups"] == {"backbone": 1, "panoptic_head": 1}
    assert report["peak_vram_mib"] is None
    assert registrations == [True]
    assert model.init_called is True
    assert model.preprocess_training is False
    assert built_configs[0]["backbone"] == {
        "type": "MiTB0Backbone",
        "init_cfg": None,
        "with_cp": False,
    }


@pytest.mark.parametrize(
    ("height", "width"),
    [(32, 160), (128, 100)],
)
def test_hybrid_fixture_rejects_invalid_spatial_contract(
    height: int,
    width: int,
) -> None:
    with pytest.raises(ValueError, match="at least 64 and divisible by 32"):
        run_mit_b0_mask2former_fixture(
            device="cpu",
            image_height=height,
            image_width=width,
        )


def test_hybrid_fixture_cli_prints_json_and_returns_success(capsys) -> None:
    report = {"status": "pass", "config": {}, "fixture": {}, "losses": {}}

    exit_code = main(
        [
            "--json",
            "--device",
            "cuda:0",
            "--image-height",
            "128",
            "--image-width",
            "160",
        ],
        runner=lambda **kwargs: report,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == report
    assert captured.err == ""


def test_hybrid_fixture_cli_reports_runner_failure(capsys) -> None:
    def failed_runner(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("hybrid fixture failed")

    exit_code = main([], runner=failed_runner)

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert captured.err == "ERROR: RuntimeError: hybrid fixture failed\n"


@pytest.mark.parametrize(
    ("status", "expected_line", "exit_code"),
    [
        ("pass", "[OK] MiT-B0 Mask2Former fixture passed", 0),
        ("fail", "[FAIL] MiT-B0 Mask2Former fixture failed", 2),
    ],
)
def test_hybrid_fixture_cli_human_output(
    status: str,
    expected_line: str,
    exit_code: int,
    capsys,
) -> None:
    report = {
        "status": status,
        "config": {"architecture": {"backbone_type": "MiTB0Backbone"}},
        "fixture": {"device": "cuda:0", "image_size": [128, 160]},
        "losses": {"loss_cls": 1.0},
        "total_loss": 1.0,
        "gradient_tensors": 2,
        "gradient_groups": {"backbone": 1, "panoptic_head": 1},
        "peak_vram_mib": 512.0,
    }

    observed_exit_code = main([], runner=lambda **kwargs: report)

    captured = capsys.readouterr()
    assert observed_exit_code == exit_code
    assert expected_line in captured.out
    assert "gradient_groups=" in captured.out
    assert captured.err == ""
