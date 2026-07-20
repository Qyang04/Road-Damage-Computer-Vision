"""MMDetection registration adapter for MMSegmentation's official MiT-B0."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mmdet.registry import MODELS  # type: ignore[reportMissingImports]
from mmseg.models.backbones import (  # type: ignore[reportMissingImports]
    MixVisionTransformer,
)


MIT_B0_OUTPUT_CHANNELS = (32, 64, 160, 256)
MIT_OUTPUT_STRIDES = (4, 8, 16, 32)


@MODELS.register_module()
class MiTB0Backbone(MixVisionTransformer):
    """Locked official MiT-B0 preset exposed through MMDetection's registry."""

    def __init__(
        self,
        *,
        init_cfg: dict[str, object] | None = None,
        with_cp: bool = False,
    ) -> None:
        super().__init__(
            in_channels=3,
            embed_dims=32,
            num_stages=4,
            num_layers=(2, 2, 2, 2),
            num_heads=(1, 2, 5, 8),
            patch_sizes=(7, 3, 3, 3),
            strides=(4, 2, 2, 2),
            sr_ratios=(8, 4, 2, 1),
            out_indices=(0, 1, 2, 3),
            mlp_ratio=4,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            act_cfg={"type": "GELU"},
            norm_cfg={"type": "LN", "eps": 1e-6},
            init_cfg=init_cfg,
            with_cp=with_cp,
        )


def validate_mit_b0_feature_shapes(
    input_shape: Sequence[int],
    features: Sequence[Any],
) -> tuple[tuple[int, ...], ...]:
    """Require the four channel/stride contracts consumed by Mask2Former."""

    if len(input_shape) != 4:
        raise ValueError("MiT-B0 input shape must be NCHW")
    batch, channels, height, width = (int(value) for value in input_shape)
    if batch < 1 or channels != 3 or height < 32 or width < 32:
        raise ValueError("MiT-B0 input must be a positive RGB batch of at least 32x32")
    if height % 32 != 0 or width % 32 != 0:
        raise ValueError("MiT-B0 smoke dimensions must be divisible by 32")
    if len(features) != 4:
        raise ValueError("MiT-B0 must return four feature tensors")

    observed = tuple(tuple(int(value) for value in feature.shape) for feature in features)
    for stage, (shape, output_channels, stride) in enumerate(
        zip(observed, MIT_B0_OUTPUT_CHANNELS, MIT_OUTPUT_STRIDES, strict=True)
    ):
        expected = (batch, output_channels, height // stride, width // stride)
        if shape != expected:
            raise ValueError(
                f"MiT-B0 stage {stage} shape must be {expected}; observed {shape}"
            )
    return observed
