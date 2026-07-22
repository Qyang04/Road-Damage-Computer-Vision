"""Synthetic loss/backward gate for the plain MiT-B0 Mask2Former hybrid."""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import prepare_mit_b0_mask2former_config
from .contracts import ROAD_DAMAGE_NUM_THINGS_CLASSES
from .official_fixture import (
    OFFICIAL_MASK2FORMER_CONFIG,
    FixtureRuntime,
)


SCHEMA_VERSION = "1.0"


def run_mit_b0_mask2former_fixture(
    *,
    runtime: FixtureRuntime | None = None,
    device: str = "cuda:0",
    image_height: int = 128,
    image_width: int = 160,
) -> dict[str, object]:
    """Build the current-class hybrid and run one synthetic loss/backward pass."""

    if (
        image_height < 64
        or image_width < 64
        or image_height % 32 != 0
        or image_width % 32 != 0
    ):
        raise ValueError(
            "image height and width must each be at least 64 and divisible by 32"
        )

    resolved_runtime = runtime or _load_runtime()
    torch_module = resolved_runtime.torch
    is_cuda = device.casefold().startswith("cuda")
    device_object = torch_module.device(device)
    if is_cuda and not torch_module.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    resolved_runtime.register_modules()
    config = resolved_runtime.load_config(OFFICIAL_MASK2FORMER_CONFIG)
    model_config, architecture = prepare_mit_b0_mask2former_config(config)
    config_source = _config_source_path(config)

    torch_module.manual_seed(42)
    if is_cuda:
        torch_module.cuda.init()
        torch_module.cuda.manual_seed_all(42)
        torch_module.cuda.reset_peak_memory_stats(device_object)

    model = resolved_runtime.build_model(model_config)
    model.init_weights()
    model.to(device=device_object)
    model.train()

    packed_inputs = resolved_runtime.make_inputs(
        batch_size=1,
        image_shapes=[(3, image_height, image_width)],
        num_items=[2],
        num_classes=ROAD_DAMAGE_NUM_THINGS_CLASSES,
        with_mask=True,
        device=device,
    )
    processed = model.data_preprocessor(packed_inputs, training=False)
    losses = model.loss(processed["inputs"], processed["data_samples"])
    named_losses = _named_loss_tensors(torch_module, losses)
    if not named_losses:
        raise RuntimeError("MiT-B0 Mask2Former returned no loss tensors")
    if not all(_is_finite(torch_module, tensor) for tensor in named_losses.values()):
        raise RuntimeError("MiT-B0 Mask2Former returned a non-finite loss")

    mean_losses = [tensor.mean() for tensor in named_losses.values()]
    total_loss = mean_losses[0]
    for mean_loss in mean_losses[1:]:
        total_loss = total_loss + mean_loss
    total_loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    finite_gradients = bool(gradients) and all(
        _is_finite(torch_module, gradient) for gradient in gradients
    )
    if not finite_gradients:
        raise RuntimeError("MiT-B0 Mask2Former produced missing or non-finite gradients")

    gradient_groups = {
        "backbone": _finite_gradient_count(
            torch_module,
            model.backbone.parameters(),
            "backbone",
        ),
        "panoptic_head": _finite_gradient_count(
            torch_module,
            model.panoptic_head.parameters(),
            "panoptic head",
        ),
    }

    if is_cuda:
        torch_module.cuda.synchronize(device_object)
        peak_vram_mib: float | None = round(
            torch_module.cuda.max_memory_allocated(device_object) / (1024**2),
            2,
        )
    else:
        peak_vram_mib = None

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "config": {
            "reference": OFFICIAL_MASK2FORMER_CONFIG,
            "source": str(config_source),
            "source_sha256": _sha256_file(config_source),
            "model_config_sha256": hashlib.sha256(
                repr(model_config).encode("utf-8")
            ).hexdigest(),
            "architecture": architecture,
        },
        "fixture": {
            "device": device,
            "image_size": [image_height, image_width],
            "instances": 2,
            "num_classes": ROAD_DAMAGE_NUM_THINGS_CLASSES,
        },
        "losses": {
            name: float(tensor.detach().mean().item())
            for name, tensor in named_losses.items()
        },
        "total_loss": float(total_loss.detach().item()),
        "finite_gradients": finite_gradients,
        "gradient_tensors": len(gradients),
        "gradient_groups": gradient_groups,
        "peak_vram_mib": peak_vram_mib,
    }


def _load_runtime() -> FixtureRuntime:
    import torch
    from mmengine.hub import get_config  # type: ignore[reportMissingImports]
    from mmdet.registry import MODELS  # type: ignore[reportMissingImports]
    from mmdet.testing import demo_mm_inputs  # type: ignore[reportMissingImports]
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]

    def register_modules() -> None:
        register_all_modules(init_default_scope=True)
        importlib.import_module("src.models.mit_mask2former.backbone")

    return FixtureRuntime(
        torch=torch,
        load_config=get_config,
        build_model=MODELS.build,
        make_inputs=demo_mm_inputs,
        register_modules=register_modules,
    )


def _named_loss_tensors(
    torch_module: Any,
    losses: Mapping[str, Any],
) -> dict[str, Any]:
    named: dict[str, Any] = {}

    def collect(name: str, value: Any) -> None:
        if torch_module.is_tensor(value):
            named[name] = value
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, item in enumerate(value):
                collect(f"{name}[{index}]", item)

    for loss_name, loss_value in losses.items():
        if "loss" in loss_name.casefold():
            collect(loss_name, loss_value)
    return named


def _finite_gradient_count(
    torch_module: Any,
    parameters: Any,
    group_name: str,
) -> int:
    gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients or not all(
        _is_finite(torch_module, gradient) for gradient in gradients
    ):
        raise RuntimeError(f"MiT-B0 Mask2Former {group_name} gradients are invalid")
    return len(gradients)


def _config_source_path(config: Any) -> Path:
    filename = getattr(config, "filename", None)
    if not filename:
        raise ValueError("resolved official config does not expose its source filename")
    path = Path(str(filename)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"official config source does not exist: {path}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite(torch_module: Any, tensor: Any) -> bool:
    return bool(torch_module.isfinite(tensor).all().item())
