"""Tests for the project-registered, locked MiT-B0 backbone adapter."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest  # type: ignore[reportMissingImports]


MODULE_NAME = "src.models.mit_mask2former.backbone"


class FakeRegistry:
    """Small MMEngine-style registry test double."""

    def __init__(self) -> None:
        self.modules: dict[str, type] = {}

    def register_module(self):
        def register(module: type) -> type:
            self.modules[module.__name__] = module
            return module

        return register


class FakeMixVisionTransformer:
    """Record the constructor values passed to MMSegmentation's MiT."""

    def __init__(self, **kwargs: object) -> None:
        self.constructor = kwargs


def _load_backbone(monkeypatch):
    registry = FakeRegistry()
    mmdet = ModuleType("mmdet")
    mmdet.__path__ = []  # type: ignore[attr-defined]
    mmdet_registry = ModuleType("mmdet.registry")
    mmdet_registry.MODELS = registry  # type: ignore[attr-defined]
    mmseg = ModuleType("mmseg")
    mmseg.__path__ = []  # type: ignore[attr-defined]
    mmseg_models = ModuleType("mmseg.models")
    mmseg_models.__path__ = []  # type: ignore[attr-defined]
    mmseg_backbones = ModuleType("mmseg.models.backbones")
    mmseg_backbones.MixVisionTransformer = (  # type: ignore[attr-defined]
        FakeMixVisionTransformer
    )

    for name, module in {
        "mmdet": mmdet,
        "mmdet.registry": mmdet_registry,
        "mmseg": mmseg,
        "mmseg.models": mmseg_models,
        "mmseg.models.backbones": mmseg_backbones,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, MODULE_NAME, raising=False)
    return importlib.import_module(MODULE_NAME), registry


def test_mit_b0_registers_locked_official_mmseg_preset(monkeypatch) -> None:
    backbone, registry = _load_backbone(monkeypatch)
    init_cfg = {"type": "Pretrained", "checkpoint": "official-mit-b0.pth"}

    model = backbone.MiTB0Backbone(init_cfg=init_cfg, with_cp=True)

    assert registry.modules == {"MiTB0Backbone": backbone.MiTB0Backbone}
    assert model.constructor == {
        "in_channels": 3,
        "embed_dims": 32,
        "num_stages": 4,
        "num_layers": (2, 2, 2, 2),
        "num_heads": (1, 2, 5, 8),
        "patch_sizes": (7, 3, 3, 3),
        "strides": (4, 2, 2, 2),
        "sr_ratios": (8, 4, 2, 1),
        "out_indices": (0, 1, 2, 3),
        "mlp_ratio": 4,
        "qkv_bias": True,
        "drop_rate": 0.0,
        "attn_drop_rate": 0.0,
        "drop_path_rate": 0.1,
        "act_cfg": {"type": "GELU"},
        "norm_cfg": {"type": "LN", "eps": 1e-6},
        "init_cfg": init_cfg,
        "with_cp": True,
    }


def test_mit_b0_does_not_accept_silent_architecture_overrides(monkeypatch) -> None:
    backbone, _ = _load_backbone(monkeypatch)

    with pytest.raises(TypeError, match="embed_dims"):
        backbone.MiTB0Backbone(embed_dims=64)


def test_mit_b0_feature_validator_accepts_non_square_four_scale_outputs(
    monkeypatch,
) -> None:
    backbone, _ = _load_backbone(monkeypatch)
    outputs = [
        SimpleNamespace(shape=(2, 32, 32, 40)),
        SimpleNamespace(shape=(2, 64, 16, 20)),
        SimpleNamespace(shape=(2, 160, 8, 10)),
        SimpleNamespace(shape=(2, 256, 4, 5)),
    ]

    shapes = backbone.validate_mit_b0_feature_shapes((2, 3, 128, 160), outputs)

    assert shapes == (
        (2, 32, 32, 40),
        (2, 64, 16, 20),
        (2, 160, 8, 10),
        (2, 256, 4, 5),
    )


@pytest.mark.parametrize(
    ("input_shape", "outputs", "message"),
    [
        ((1, 3, 100, 128), [], "divisible by 32"),
        ((1, 3, 128, 128), [], "four feature tensors"),
        (
            (1, 3, 128, 128),
            [
                SimpleNamespace(shape=(1, 64, 32, 32)),
                SimpleNamespace(shape=(1, 64, 16, 16)),
                SimpleNamespace(shape=(1, 160, 8, 8)),
                SimpleNamespace(shape=(1, 256, 4, 4)),
            ],
            "stage 0",
        ),
    ],
)
def test_mit_b0_feature_validator_rejects_contract_mismatches(
    monkeypatch,
    input_shape: tuple[int, ...],
    outputs: list[SimpleNamespace],
    message: str,
) -> None:
    backbone, _ = _load_backbone(monkeypatch)

    with pytest.raises(ValueError, match=message):
        backbone.validate_mit_b0_feature_shapes(input_shape, outputs)
