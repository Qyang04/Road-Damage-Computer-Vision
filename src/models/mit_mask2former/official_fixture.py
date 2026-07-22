"""Offline proof that the official MMDetection Mask2Former stack works."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1.0"
OFFICIAL_MASK2FORMER_CONFIG = (
    "mmdet::mask2former/mask2former_r50_8xb2-lsj-50e_coco.py"
)


@dataclass(frozen=True)
class FixtureRuntime:
    """Lazily supplied framework dependencies for the official fixture."""

    torch: Any
    load_config: Callable[[str], Any]
    build_model: Callable[[MutableMapping[str, Any]], Any]
    make_inputs: Callable[..., dict[str, object]]
    register_modules: Callable[[], None]


def prepare_official_model_config(
    config: Mapping[str, Any],
) -> tuple[MutableMapping[str, Any], dict[str, object]]:
    """Validate the official reference and make an offline-safe model copy."""

    model = _require_mapping(config.get("model"), "model")
    backbone = _require_mapping(model.get("backbone"), "model.backbone")
    head = _require_mapping(model.get("panoptic_head"), "model.panoptic_head")
    fusion_head = _require_mapping(
        model.get("panoptic_fusion_head"),
        "model.panoptic_fusion_head",
    )

    _expect(model.get("type"), "Mask2Former", "official model type")
    _expect(backbone.get("type"), "ResNet", "official ResNet backbone")
    _expect(backbone.get("depth"), 50, "official ResNet-50 backbone")
    _expect(head.get("type"), "Mask2FormerHead", "official panoptic head")
    _expect(head.get("num_things_classes"), 80, "official 80 thing classes")
    _expect(head.get("num_stuff_classes"), 0, "official zero stuff classes")
    _expect(head.get("num_queries"), 100, "official 100 queries")
    _expect(
        fusion_head.get("type"),
        "MaskFormerFusionHead",
        "official fusion head",
    )
    _expect(
        fusion_head.get("num_things_classes"),
        80,
        "official fusion-head thing classes",
    )
    _expect(
        fusion_head.get("num_stuff_classes"),
        0,
        "official fusion-head stuff classes",
    )

    init_cfg = _require_mapping(
        backbone.get("init_cfg"),
        "model.backbone.init_cfg",
    )
    _expect(init_cfg.get("type"), "Pretrained", "official pretrained init")
    _expect(
        init_cfg.get("checkpoint"),
        "torchvision://resnet50",
        "official ResNet-50 checkpoint",
    )

    model_copy = _require_mutable_mapping(
        copy.deepcopy(model),
        "copied model",
    )
    copied_backbone = _require_mutable_mapping(
        model_copy.get("backbone"),
        "copied model.backbone",
    )
    copied_backbone["init_cfg"] = None
    evidence = {
        "model_type": "Mask2Former",
        "backbone_type": "ResNet",
        "backbone_depth": 50,
        "num_things_classes": 80,
        "num_stuff_classes": 0,
        "num_queries": 100,
        "external_pretrained_init_disabled": True,
    }
    return model_copy, evidence


def run_official_mask2former_fixture(
    *,
    runtime: FixtureRuntime | None = None,
    device: str = "cuda:0",
    image_size: int = 128,
) -> dict[str, object]:
    """Build the official model and run an offline synthetic loss/backward."""

    if image_size < 64 or image_size % 32 != 0:
        raise ValueError("image_size must be at least 64 and divisible by 32")

    resolved_runtime = runtime or _load_runtime()
    torch_module = resolved_runtime.torch
    is_cuda = device.casefold().startswith("cuda")
    device_object = torch_module.device(device)
    if is_cuda and not torch_module.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    resolved_runtime.register_modules()
    config = resolved_runtime.load_config(OFFICIAL_MASK2FORMER_CONFIG)
    model_config, architecture = prepare_official_model_config(config)
    config_source = _config_source_path(config)
    resolved_text = str(getattr(config, "pretty_text", repr(config)))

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
        image_shapes=[(3, image_size, image_size)],
        num_items=[2],
        num_classes=80,
        with_mask=True,
        device=device,
    )
    processed = model.data_preprocessor(packed_inputs, training=False)
    losses = model.loss(processed["inputs"], processed["data_samples"])
    named_losses = _named_loss_tensors(torch_module, losses)
    if not named_losses:
        raise RuntimeError("official Mask2Former returned no loss tensors")
    if not all(_is_finite(torch_module, tensor) for tensor in named_losses.values()):
        raise RuntimeError("official Mask2Former returned a non-finite loss")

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
        raise RuntimeError("official Mask2Former produced missing or non-finite gradients")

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
            "resolved_sha256": hashlib.sha256(
                resolved_text.encode("utf-8")
            ).hexdigest(),
            "architecture": architecture,
        },
        "fixture": {
            "device": device,
            "image_size": [image_size, image_size],
            "instances": 2,
        },
        "losses": {
            name: float(tensor.detach().mean().item())
            for name, tensor in named_losses.items()
        },
        "total_loss": float(total_loss.detach().item()),
        "finite_gradients": finite_gradients,
        "gradient_tensors": len(gradients),
        "peak_vram_mib": peak_vram_mib,
    }


def _load_runtime() -> FixtureRuntime:
    import torch
    from mmengine.hub import get_config  # type: ignore[reportMissingImports]
    from mmdet.registry import MODELS  # type: ignore[reportMissingImports]
    from mmdet.testing import demo_mm_inputs  # type: ignore[reportMissingImports]
    from mmdet.utils import register_all_modules  # type: ignore[reportMissingImports]

    return FixtureRuntime(
        torch=torch,
        load_config=get_config,
        build_model=MODELS.build,
        make_inputs=demo_mm_inputs,
        register_modules=lambda: register_all_modules(init_default_scope=True),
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


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _require_mutable_mapping(value: Any, name: str) -> MutableMapping[str, Any]:
    if not isinstance(value, MutableMapping):
        raise ValueError(f"{name} must be a mutable mapping")
    return value


def _expect(observed: Any, expected: Any, name: str) -> None:
    if observed != expected:
        raise ValueError(f"{name} must be {expected!r}; observed {observed!r}")
