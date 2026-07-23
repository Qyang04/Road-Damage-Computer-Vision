"""Build the plain MiT-B0 integration from the official Mask2Former config."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

from .contracts import (
    MASK2FORMER_NUM_QUERIES,
    MIT_B0_OUTPUT_CHANNELS,
    MIT_OUTPUT_STRIDES,
    ROAD_DAMAGE_NUM_THINGS_CLASSES,
)
from .official_fixture import prepare_official_model_config


OFFICIAL_R50_OUTPUT_CHANNELS = (256, 512, 1024, 2048)


def prepare_mit_b0_mask2former_config(
    config: Mapping[str, Any],
    *,
    training_image_size: int = 640,
    pretrained_checkpoint: str | Path | None = None,
    num_things_classes: int = ROAD_DAMAGE_NUM_THINGS_CLASSES,
) -> tuple[MutableMapping[str, Any], dict[str, object]]:
    """Replace the official backbone and class contracts with validated values."""

    if training_image_size < 64 or training_image_size % 32:
        raise ValueError(
            "training image size must be at least 64 and divisible by 32"
        )
    if (
        isinstance(num_things_classes, bool)
        or not isinstance(num_things_classes, int)
        or num_things_classes <= 0
    ):
        raise ValueError("number of thing classes must be a positive integer")

    model_config, _ = prepare_official_model_config(config)
    data_preprocessor = _mutable_mapping(
        model_config.get("data_preprocessor"),
        "data_preprocessor",
    )
    batch_augments = data_preprocessor.get("batch_augments")
    if not isinstance(batch_augments, list) or len(batch_augments) != 1:
        raise ValueError("official data preprocessor must have one batch augment")
    batch_pad = _mutable_mapping(batch_augments[0], "batch fixed-size pad")
    head = _mutable_mapping(model_config.get("panoptic_head"), "panoptic_head")
    fusion_head = _mutable_mapping(
        model_config.get("panoptic_fusion_head"),
        "panoptic_fusion_head",
    )
    pixel_decoder = _mapping(head.get("pixel_decoder"), "pixel_decoder")

    _expect(
        head.get("in_channels"),
        list(OFFICIAL_R50_OUTPUT_CHANNELS),
        "official input channels",
    )
    _expect(
        head.get("strides"),
        list(MIT_OUTPUT_STRIDES),
        "official feature strides",
    )
    _expect(head.get("feat_channels"), 256, "official feature channels")
    _expect(head.get("out_channels"), 256, "official output channels")
    _expect(
        head.get("num_transformer_feat_level"),
        3,
        "official three transformer feature levels",
    )
    _expect(
        pixel_decoder.get("type"),
        "MSDeformAttnPixelDecoder",
        "official pixel decoder",
    )
    _expect(
        batch_pad.get("type"),
        "BatchFixedSizePad",
        "official batch padding type",
    )
    _expect(
        batch_pad.get("size"),
        (1024, 1024),
        "official batch fixed size",
    )
    _expect(batch_pad.get("pad_mask"), True, "official batch mask padding")
    if "topology_head" in model_config:
        raise ValueError("plain baseline must not contain a topology head")

    loss_cls = _mutable_mapping(head.get("loss_cls"), "panoptic_head.loss_cls")
    checkpoint = _checkpoint_value(pretrained_checkpoint)
    model_config["backbone"] = {
        "type": "MiTB0Backbone",
        "init_cfg": (
            {"type": "Pretrained", "checkpoint": checkpoint}
            if checkpoint is not None
            else None
        ),
        "with_cp": False,
    }
    batch_pad["size"] = (training_image_size, training_image_size)
    head["in_channels"] = list(MIT_B0_OUTPUT_CHANNELS)
    head["strides"] = list(MIT_OUTPUT_STRIDES)
    head["num_things_classes"] = num_things_classes
    head["num_stuff_classes"] = 0
    loss_cls["class_weight"] = [1.0] * num_things_classes + [0.1]
    fusion_head["num_things_classes"] = num_things_classes
    fusion_head["num_stuff_classes"] = 0

    evidence = {
        "model_type": "Mask2Former",
        "backbone_type": "MiTB0Backbone",
        "backbone_output_channels": list(MIT_B0_OUTPUT_CHANNELS),
        "backbone_output_strides": list(MIT_OUTPUT_STRIDES),
        "num_things_classes": num_things_classes,
        "num_stuff_classes": 0,
        "num_queries": MASK2FORMER_NUM_QUERIES,
        "pixel_decoder_type": "MSDeformAttnPixelDecoder",
        "num_transformer_feat_level": 3,
        "topology_loss_enabled": False,
        "external_pretrained_init_disabled": checkpoint is None,
    }
    if checkpoint is not None:
        evidence["pretrained_checkpoint"] = checkpoint
    return model_config, evidence


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _mutable_mapping(value: Any, name: str) -> MutableMapping[str, Any]:
    if not isinstance(value, MutableMapping):
        raise ValueError(f"{name} must be a mutable mapping")
    return value


def _expect(observed: Any, expected: Any, name: str) -> None:
    if observed != expected:
        raise ValueError(f"{name} must be {expected!r}; observed {observed!r}")


def _checkpoint_value(value: str | Path | None) -> str | None:
    if value is None:
        return None
    checkpoint = str(value).strip()
    if not checkpoint:
        raise ValueError("pretrained checkpoint path must not be empty")
    return checkpoint
