"""Environment checks required before building the MiT-Mask2Former model."""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import Any


SCHEMA_VERSION = "1.0"
MIT_BACKBONE_MODULE = "src.models.mit_mask2former.backbone"
PACKAGE_IMPORTS = (
    ("setuptools", "pkg_resources"),
    ("ftfy", "ftfy"),
    ("regex", "regex"),
    ("wcwidth", "wcwidth"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("mmcv", "mmcv"),
    ("mmengine", "mmengine"),
    ("mmdet", "mmdet"),
    ("mmsegmentation", "mmseg"),
)


def check_environment(
    *,
    import_module: Callable[[str], Any] = importlib.import_module,
    distribution_version: Callable[[str], str] = importlib.metadata.version,
    python_version: Sequence[int] | None = None,
    python_executable: str | None = None,
    platform_name: str | None = None,
    nvidia_smi: Callable[[], dict[str, str | None]] | None = None,
    smoke_test: Callable[[Any, Any], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Collect evidence for the Phase 1 OpenMMLab/CUDA compatibility gate.

    Imports are performed inside this function so the checker remains import-safe on
    developer machines that do not have the GPU stack installed.
    """

    resolved_python = tuple(python_version or sys.version_info[:3])
    checks: list[dict[str, object]] = []
    versions: dict[str, str] = {}
    modules: dict[str, Any] = {}

    _append_check(
        checks,
        "python.version",
        resolved_python[:2] == (3, 11),
        f"observed {_format_version(resolved_python)}; required 3.11.x",
    )

    try:
        dependency_evidence = run_pip_check()
    except Exception as exc:
        _append_check(checks, "pip.check", False, _error_text(exc))
    else:
        _append_check(
            checks,
            "pip.check",
            True,
            "pip reports no broken requirements",
            evidence=dependency_evidence,
        )

    for distribution, module_name in PACKAGE_IMPORTS:
        try:
            modules[module_name] = import_module(module_name)
        except Exception as exc:  # OpenMMLab uses assertions for version guards.
            _append_check(checks, f"import.{module_name}", False, _error_text(exc))
        else:
            _append_check(checks, f"import.{module_name}", True, "import succeeded")

        observed = _get_distribution_version(distribution, distribution_version)
        if observed is None:
            _append_check(
                checks,
                f"version.{distribution}",
                False,
                "distribution is not installed",
            )
        else:
            versions[distribution] = observed
            compatible, requirement = _version_is_compatible(distribution, observed)
            _append_check(
                checks,
                f"version.{distribution}",
                compatible,
                f"observed {observed}; required {requirement}",
            )

    _import_optional("torch.utils.cpp_extension", import_module, checks)
    _import_optional(MIT_BACKBONE_MODULE, import_module, checks)

    lite_version = _get_distribution_version("mmcv-lite", distribution_version)
    full_mmcv_present = "mmcv" in versions
    if lite_version is not None:
        _append_check(
            checks,
            "mmcv_distribution",
            False,
            f"mmcv-lite {lite_version} is installed; full mmcv is required",
        )
    else:
        _append_check(
            checks,
            "mmcv_distribution",
            full_mmcv_present,
            "full mmcv distribution detected"
            if full_mmcv_present
            else "full mmcv distribution is not installed",
        )

    ops_module = _import_optional("mmcv.ops", import_module, checks)
    attention_type = getattr(ops_module, "MultiScaleDeformableAttention", None)
    _append_check(
        checks,
        "mmcv_compiled_ops",
        ops_module is not None and attention_type is not None,
        "MultiScaleDeformableAttention is available from mmcv.ops"
        if attention_type is not None
        else "MultiScaleDeformableAttention is unavailable from mmcv.ops",
    )

    torch_module = modules.get("torch")
    torch_cuda_build = _nested_attribute(torch_module, "version", "cuda")
    cuda_available = _cuda_is_available(torch_module)
    gpu_name = _cuda_device_name(torch_module) if cuda_available else None
    _append_check(
        checks,
        "cuda.available",
        cuda_available,
        "torch reports CUDA available" if cuda_available else "torch reports no CUDA device",
    )
    _append_check(
        checks,
        "cuda.l4_device",
        _is_nvidia_l4(gpu_name),
        f"torch device 0: {gpu_name}" if gpu_name else "torch device name unavailable",
    )

    smi_query = nvidia_smi or query_nvidia_smi
    smi_evidence = smi_query()
    smi_name = smi_evidence.get("name")
    driver_version = smi_evidence.get("driver_version")
    smi_error = smi_evidence.get("error")
    _append_check(
        checks,
        "cuda.nvidia_smi",
        bool(smi_name and driver_version),
        str(smi_error)
        if smi_error
        else f"nvidia-smi device: {smi_name}; driver: {driver_version}",
    )
    device_names_match = bool(
        gpu_name and smi_name and _normalise_device_name(gpu_name) == _normalise_device_name(smi_name)
    )
    _append_check(
        checks,
        "cuda.nvidia_smi_match",
        device_names_match,
        "PyTorch and nvidia-smi identify the same device"
        if device_names_match
        else f"PyTorch reports {gpu_name!r}; nvidia-smi reports {smi_name!r}",
    )

    smoke_evidence: dict[str, object] | None = None
    if cuda_available and torch_module is not None and attention_type is not None:
        try:
            smoke_evidence = (smoke_test or run_deformable_attention_smoke)(
                torch_module,
                attention_type,
            )
        except Exception as exc:  # Compiled extension failures vary by build.
            _append_check(
                checks,
                "deformable_attention_cuda",
                False,
                _error_text(exc),
            )
        else:
            _append_check(
                checks,
                "deformable_attention_cuda",
                True,
                "CUDA forward and backward passes succeeded",
                evidence=smoke_evidence,
            )
    else:
        _append_check(
            checks,
            "deformable_attention_cuda",
            False,
            "requires torch CUDA and mmcv.ops.MultiScaleDeformableAttention",
        )

    system = {
        "python_executable": python_executable or sys.executable,
        "platform": platform_name or platform.platform(),
        "torch_cuda_build": torch_cuda_build,
        "gpu_name": gpu_name,
        "nvidia_driver": driver_version,
        "mmcv_compiler": _call_optional(ops_module, "get_compiler_version"),
        "mmcv_cuda_compiler": _call_optional(
            ops_module,
            "get_compiling_cuda_version",
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass" if all(check["status"] == "pass" for check in checks) else "fail",
        "versions": versions,
        "system": system,
        "checks": checks,
    }


def query_nvidia_smi() -> dict[str, str | None]:
    """Return the first visible NVIDIA GPU name and driver version."""

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        first_line = next(
            line.strip() for line in completed.stdout.splitlines() if line.strip()
        )
        name, driver_version = (field.strip() for field in first_line.split(",", 1))
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError) as exc:
        return {
            "name": None,
            "driver_version": None,
            "error": f"nvidia-smi query failed: {_error_text(exc)}",
        }
    return {"name": name, "driver_version": driver_version}


def run_pip_check() -> dict[str, object]:
    """Run pip's installed-distribution consistency check."""

    completed = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = "\n".join(
        part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
    )
    if completed.returncode != 0:
        detail = output or f"pip check exited with code {completed.returncode}"
        raise RuntimeError(detail)
    return {"returncode": completed.returncode, "output": output}


def run_deformable_attention_smoke(
    torch_module: Any,
    attention_type: Any,
) -> dict[str, object]:
    """Run one real MMCV deformable-attention CUDA forward/backward pass."""

    device = torch_module.device("cuda:0")
    generator = torch_module.Generator(device=device).manual_seed(42)
    attention = attention_type(
        embed_dims=8,
        num_heads=2,
        num_levels=1,
        num_points=2,
        batch_first=True,
    ).to(device=device)
    attention.eval()

    query = torch_module.randn(
        1,
        2,
        8,
        device=device,
        generator=generator,
        requires_grad=True,
    )
    value = torch_module.randn(
        1,
        4,
        8,
        device=device,
        generator=generator,
        requires_grad=True,
    )
    spatial_shapes = torch_module.tensor([[2, 2]], dtype=torch_module.long, device=device)
    level_start_index = torch_module.tensor([0], dtype=torch_module.long, device=device)
    reference_points = torch_module.rand(
        1,
        2,
        1,
        2,
        device=device,
        generator=generator,
    )

    output = attention(
        query=query,
        value=value,
        reference_points=reference_points,
        spatial_shapes=spatial_shapes,
        level_start_index=level_start_index,
    )
    output.float().square().mean().backward()
    torch_module.cuda.synchronize(device)

    gradients = (query.grad, value.grad)
    finite_output = bool(torch_module.isfinite(output).all().item())
    finite_gradients = all(
        gradient is not None and bool(torch_module.isfinite(gradient).all().item())
        for gradient in gradients
    )
    if not finite_output or not finite_gradients:
        raise RuntimeError("deformable-attention smoke produced non-finite values")

    return {
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "finite_output": finite_output,
        "finite_gradients": finite_gradients,
    }


def _version_is_compatible(distribution: str, version: str) -> tuple[bool, str]:
    requirements = {
        "setuptools": (
            (69, 5, 1),
            (69, 5, 2),
            "69.5.1 (PyTorch 2.1.0 requires pkg_resources.packaging)",
        ),
        "ftfy": ((6, 3, 1), (6, 3, 2), "6.3.1 (compatible with current wcwidth)"),
        "regex": (
            None,
            None,
            "installed; required by MMSegmentation 1.2.2 model imports",
        ),
        "wcwidth": (
            (0, 3, 5),
            (1, 0, 0),
            ">=0.3.5,<1.0.0 (compatible with PrettyTable 3.18.0)",
        ),
        "torch": (None, None, "installed; validated by CUDA operator smoke"),
        "torchvision": (None, None, "installed; validated with the PyTorch environment"),
        "mmcv": ((2, 0, 0), (2, 2, 0), ">=2.0.0,<2.2.0"),
        "mmengine": ((0, 7, 1), (1, 0, 0), ">=0.7.1,<1.0.0"),
        "mmdet": ((3, 3, 0), (3, 3, 1), "3.3.0"),
        "mmsegmentation": ((1, 2, 2), (1, 2, 3), "1.2.2"),
    }
    minimum, maximum, label = requirements[distribution]
    parsed = _parse_release(version)
    if parsed is None:
        return False, label
    if minimum is not None and parsed < minimum:
        return False, label
    if maximum is not None and parsed >= maximum:
        return False, label
    return True, label


def _parse_release(version: str) -> tuple[int, int, int] | None:
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", version)
    if match is None:
        return None
    return tuple(int(part or 0) for part in match.groups())  # type: ignore[return-value]


def _get_distribution_version(
    distribution: str,
    version_lookup: Callable[[str], str],
) -> str | None:
    try:
        return version_lookup(distribution)
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return None


def _import_optional(
    module_name: str,
    importer: Callable[[str], Any],
    checks: list[dict[str, object]],
) -> Any | None:
    try:
        module = importer(module_name)
    except Exception as exc:  # Import-time version guards may raise AssertionError.
        _append_check(checks, f"import.{module_name}", False, _error_text(exc))
        return None
    _append_check(checks, f"import.{module_name}", True, "import succeeded")
    return module


def _cuda_is_available(torch_module: Any | None) -> bool:
    try:
        return bool(torch_module is not None and torch_module.cuda.is_available())
    except (AttributeError, RuntimeError):
        return False


def _cuda_device_name(torch_module: Any) -> str | None:
    try:
        return str(torch_module.cuda.get_device_name(0))
    except (AttributeError, RuntimeError):
        return None


def _nested_attribute(value: Any, *names: str) -> Any | None:
    for name in names:
        if value is None:
            return None
        value = getattr(value, name, None)
    return value


def _call_optional(module: Any | None, name: str) -> str | None:
    callback = getattr(module, name, None)
    if not callable(callback):
        return None
    try:
        return str(callback())
    except (RuntimeError, OSError):
        return None


def _append_check(
    checks: list[dict[str, object]],
    name: str,
    passed: bool,
    detail: str,
    *,
    evidence: dict[str, object] | None = None,
) -> None:
    check: dict[str, object] = {
        "name": name,
        "status": "pass" if passed else "fail",
        "detail": detail,
    }
    if evidence is not None:
        check["evidence"] = evidence
    checks.append(check)


def _is_nvidia_l4(name: str | None) -> bool:
    return bool(name and _normalise_device_name(name) == "nvidia l4")


def _normalise_device_name(name: str) -> str:
    return " ".join(name.casefold().split())


def _format_version(version: Sequence[int]) -> str:
    return ".".join(str(part) for part in version[:3])


def _error_text(error: BaseException) -> str:
    detail = str(error).strip()
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__
