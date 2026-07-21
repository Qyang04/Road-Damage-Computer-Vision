"""Strict provenance and loading gate for official MiT-B0 ImageNet weights."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import MIT_B0_OUTPUT_CHANNELS, MIT_OUTPUT_STRIDES


MIT_B0_PRETRAINED_FILENAME = "mit_b0_20220624-7e0fe6dd.pth"
MIT_B0_PRETRAINED_URL = (
    "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/"
    f"{MIT_B0_PRETRAINED_FILENAME}"
)
MIT_B0_PRETRAINED_SHA256 = (
    "7e0fe6dd43f88b9f7f718ddeec691f00711490058ea17882d9027c822f2f48a8"
)
MIT_B0_PRETRAINED_TENSOR_COUNT = 160


@dataclass(frozen=True)
class PretrainedRuntime:
    """Lazily supplied framework objects for a testable loading gate."""

    torch: Any
    build_backbone: Callable[[], Any]
    expected_sha256: str = MIT_B0_PRETRAINED_SHA256


def run_mit_b0_pretrained_gate(
    checkpoint_path: str | Path,
    *,
    runtime: PretrainedRuntime | None = None,
    device: str = "cpu",
    image_height: int = 128,
    image_width: int = 160,
) -> dict[str, object]:
    """Strictly load the frozen checkpoint and run one backbone forward pass."""

    _validate_spatial_contract(image_height, image_width)
    expected_sha256 = (runtime.expected_sha256 if runtime else MIT_B0_PRETRAINED_SHA256)
    provenance = verify_mit_b0_checkpoint_file(
        checkpoint_path,
        expected_sha256=expected_sha256,
    )
    checkpoint = Path(str(provenance["path"]))

    resolved_runtime = runtime or _load_runtime()
    torch_module = resolved_runtime.torch
    checkpoint_state = torch_module.load(
        str(checkpoint),
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint_state, Mapping):
        raise TypeError("MiT-B0 checkpoint must contain a tensor mapping")
    if len(checkpoint_state) != MIT_B0_PRETRAINED_TENSOR_COUNT:
        raise ValueError(
            "MiT-B0 checkpoint must contain exactly "
            f"{MIT_B0_PRETRAINED_TENSOR_COUNT} tensor entries; "
            f"observed {len(checkpoint_state)}"
        )
    if not all(
        isinstance(key, str) and torch_module.is_tensor(value)
        for key, value in checkpoint_state.items()
    ):
        raise TypeError("MiT-B0 checkpoint must map string keys to tensors")
    if not all(
        bool(torch_module.isfinite(value).all().item())
        for value in checkpoint_state.values()
    ):
        raise ValueError("MiT-B0 checkpoint contains non-finite tensors")

    torch_module.manual_seed(42)
    backbone = resolved_runtime.build_backbone()
    backbone.init_weights()
    initial_state = _clone_state(backbone.state_dict())
    _validate_state_contract(initial_state, checkpoint_state)

    load_result = backbone.load_state_dict(checkpoint_state, strict=True)
    missing_keys = list(getattr(load_result, "missing_keys", ()))
    unexpected_keys = list(getattr(load_result, "unexpected_keys", ()))
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "MiT-B0 strict load reported missing or unexpected keys: "
            f"missing={missing_keys}, unexpected={unexpected_keys}"
        )

    loaded_state = backbone.state_dict()
    changed_tensor_count = sum(
        not bool(torch_module.equal(initial_state[key], loaded_state[key]))
        for key in initial_state
    )
    if changed_tensor_count == 0:
        raise RuntimeError("MiT-B0 checkpoint load did not change any backbone tensor")

    is_cuda = device.casefold().startswith("cuda")
    if is_cuda and not torch_module.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    device_object = torch_module.device(device)
    backbone.to(device=device_object)
    backbone.eval()
    inputs = torch_module.randn(
        (1, 3, image_height, image_width),
        device=device_object,
    )
    with torch_module.no_grad():
        features = backbone(inputs)
    feature_shapes = _validate_feature_shapes(inputs.shape, features)
    if not all(
        bool(torch_module.isfinite(feature).all().item()) for feature in features
    ):
        raise RuntimeError("MiT-B0 pretrained forward produced non-finite features")

    return {
        "schema_version": "1.0",
        "status": "pass",
        "checkpoint": {
            **provenance,
            "tensor_count": len(checkpoint_state),
        },
        "loading": {
            "model_tensor_count": len(initial_state),
            "loaded_tensor_count": len(loaded_state),
            "changed_tensor_count": changed_tensor_count,
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
            "strict": True,
            "finite": True,
        },
        "fixture": {
            "device": device,
            "input_shape": [1, 3, image_height, image_width],
            "feature_shapes": [list(shape) for shape in feature_shapes],
        },
    }


def verify_mit_b0_checkpoint_file(
    checkpoint_path: str | Path,
    *,
    expected_sha256: str = MIT_B0_PRETRAINED_SHA256,
) -> dict[str, object]:
    """Verify the exact checkpoint bytes before config or model construction."""

    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"MiT-B0 pretrained checkpoint not found: {checkpoint}")
    checkpoint_sha256 = _sha256_file(checkpoint)
    if checkpoint_sha256 != expected_sha256:
        raise ValueError(
            "MiT-B0 checkpoint SHA-256 mismatch; "
            f"expected {expected_sha256}, observed {checkpoint_sha256}"
        )
    return {
        "path": str(checkpoint),
        "filename": MIT_B0_PRETRAINED_FILENAME,
        "source_url": MIT_B0_PRETRAINED_URL,
        "sha256": checkpoint_sha256,
        "bytes": checkpoint.stat().st_size,
    }


def _load_runtime() -> PretrainedRuntime:
    import torch

    from .backbone import MiTB0Backbone

    return PretrainedRuntime(torch=torch, build_backbone=MiTB0Backbone)


def _validate_state_contract(
    model_state: Mapping[str, Any],
    checkpoint_state: Mapping[str, Any],
) -> None:
    if len(model_state) != MIT_B0_PRETRAINED_TENSOR_COUNT:
        raise ValueError(
            "MiT-B0 model must expose exactly "
            f"{MIT_B0_PRETRAINED_TENSOR_COUNT} tensors; observed {len(model_state)}"
        )
    model_keys = set(model_state)
    checkpoint_keys = set(checkpoint_state)
    if model_keys != checkpoint_keys:
        missing = sorted(model_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - model_keys)
        raise ValueError(
            "MiT-B0 checkpoint key mismatch: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    for key in model_state:
        if tuple(model_state[key].shape) != tuple(checkpoint_state[key].shape):
            raise ValueError(
                f"MiT-B0 checkpoint shape mismatch for {key}: "
                f"expected {tuple(model_state[key].shape)}, "
                f"observed {tuple(checkpoint_state[key].shape)}"
            )


def _clone_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def _validate_spatial_contract(height: int, width: int) -> None:
    if (
        height < 64
        or width < 64
        or height % 32 != 0
        or width % 32 != 0
    ):
        raise ValueError(
            "image height and width must each be at least 64 and divisible by 32"
        )


def _validate_feature_shapes(
    input_shape: Sequence[int],
    features: Sequence[Any],
) -> tuple[tuple[int, ...], ...]:
    if len(features) != 4:
        raise RuntimeError("MiT-B0 pretrained forward must return four features")
    batch, _, height, width = (int(value) for value in input_shape)
    observed = tuple(tuple(int(value) for value in feature.shape) for feature in features)
    for stage, (shape, channels, stride) in enumerate(
        zip(observed, MIT_B0_OUTPUT_CHANNELS, MIT_OUTPUT_STRIDES, strict=True)
    ):
        expected = (batch, channels, height // stride, width // stride)
        if shape != expected:
            raise RuntimeError(
                f"MiT-B0 pretrained stage {stage} shape must be {expected}; "
                f"observed {shape}"
            )
    return observed


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
