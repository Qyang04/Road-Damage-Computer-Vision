"""Tests for the MiT-Mask2Former Phase 1 environment gate."""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest  # type: ignore[reportMissingImports]

from scripts.check_mit_mask2former_env import main
from src.models.mit_mask2former import environment
from src.models.mit_mask2former.environment import (
    check_environment,
    query_nvidia_smi,
    run_deformable_attention_smoke,
)


VERSIONS = {
    "setuptools": "69.5.1",
    "ftfy": "6.3.1",
    "regex": "2024.5.15",
    "wcwidth": "0.8.2",
    "torch": "2.3.0",
    "torchvision": "0.18.0",
    "mmcv": "2.1.0",
    "mmengine": "0.10.4",
    "mmdet": "3.3.0",
    "mmsegmentation": "1.2.2",
}
REAL_RUN_PIP_CHECK = environment.run_pip_check


class FakeCuda:
    """Small torch.cuda substitute for dependency-free unit tests."""

    def __init__(self, *, available: bool = True, name: str = "NVIDIA L4") -> None:
        self._available = available
        self._name = name

    def is_available(self) -> bool:
        return self._available

    def get_device_name(self, index: int) -> str:
        assert index == 0
        return self._name


def _version_lookup(overrides: dict[str, str] | None = None):
    versions = {**VERSIONS, **(overrides or {})}

    def lookup(distribution: str) -> str:
        if distribution not in versions:
            raise PackageNotFoundError(distribution)
        return versions[distribution]

    return lookup


def _importer(*, cuda: FakeCuda | None = None, missing: set[str] | None = None):
    missing_modules = missing or set()
    torch_module = SimpleNamespace(
        cuda=cuda or FakeCuda(),
        version=SimpleNamespace(cuda="12.1"),
    )
    ops_module = SimpleNamespace(
        MultiScaleDeformableAttention=object,
        get_compiler_version=lambda: "GCC 11.2",
        get_compiling_cuda_version=lambda: "12.1",
    )
    modules = {
        "pkg_resources": SimpleNamespace(),
        "ftfy": SimpleNamespace(),
        "regex": SimpleNamespace(),
        "wcwidth": SimpleNamespace(),
        "torch": torch_module,
        "torch.utils.cpp_extension": SimpleNamespace(),
        "torchvision": SimpleNamespace(),
        "mmcv": SimpleNamespace(),
        "mmcv.ops": ops_module,
        "mmengine": SimpleNamespace(),
        "mmdet": SimpleNamespace(),
        "mmseg": SimpleNamespace(),
        "src.models.mit_mask2former.backbone": SimpleNamespace(
            MiTB0Backbone=object
        ),
    }

    def import_module(name: str):
        if name in missing_modules:
            raise ModuleNotFoundError(name)
        return modules[name]

    return import_module


def _check(report: dict[str, object], name: str) -> dict[str, object]:
    checks = report["checks"]
    assert isinstance(checks, list)
    return next(check for check in checks if check["name"] == name)


@pytest.fixture(autouse=True)
def _stub_clean_pip_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        environment,
        "run_pip_check",
        lambda: {"returncode": 0, "output": "No broken requirements found."},
        raising=False,
    )


def test_environment_gate_passes_supported_full_mmcv_l4_stack() -> None:
    smoke_calls: list[tuple[object, object]] = []

    def smoke_test(torch_module: object, attention_type: object) -> dict[str, object]:
        smoke_calls.append((torch_module, attention_type))
        return {"output_shape": [1, 2, 8], "finite_gradients": True}

    report = check_environment(
        import_module=_importer(),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        python_executable="/env/bin/python",
        platform_name="Linux-6-test",
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=smoke_test,
    )

    assert report["status"] == "pass"
    assert report["versions"] == VERSIONS
    assert report["system"] == {
        "python_executable": "/env/bin/python",
        "platform": "Linux-6-test",
        "torch_cuda_build": "12.1",
        "gpu_name": "NVIDIA L4",
        "nvidia_driver": "550.54",
        "mmcv_compiler": "GCC 11.2",
        "mmcv_cuda_compiler": "12.1",
    }
    assert _check(report, "mmcv_compiled_ops")["status"] == "pass"
    assert (
        _check(report, "import.src.models.mit_mask2former.backbone")["status"]
        == "pass"
    )
    assert _check(report, "deformable_attention_cuda")["evidence"] == {
        "output_shape": [1, 2, 8],
        "finite_gradients": True,
    }
    assert len(smoke_calls) == 1


def test_environment_gate_reports_all_missing_modules_without_import_crash() -> None:
    smoke_called = False

    def smoke_test(*args: object) -> dict[str, object]:
        nonlocal smoke_called
        smoke_called = True
        return {}

    report = check_environment(
        import_module=_importer(missing={"mmcv", "mmcv.ops", "mmseg"}),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 9),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=smoke_test,
    )

    assert report["status"] == "fail"
    assert _check(report, "import.mmcv")["status"] == "fail"
    assert _check(report, "import.mmseg")["status"] == "fail"
    assert _check(report, "mmcv_compiled_ops")["status"] == "fail"
    assert _check(report, "deformable_attention_cuda")["status"] == "fail"
    assert smoke_called is False


def test_environment_gate_fails_when_pkg_resources_is_unavailable() -> None:
    report = check_environment(
        import_module=_importer(missing={"pkg_resources"}),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    missing_import = _check(report, "import.pkg_resources")
    assert missing_import["status"] == "fail"
    assert missing_import["detail"] == "ModuleNotFoundError: pkg_resources"


def test_environment_gate_fails_when_mmseg_tokenizer_dependencies_are_missing() -> None:
    report = check_environment(
        import_module=_importer(missing={"ftfy", "regex"}),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    for module_name in ("ftfy", "regex"):
        missing_import = _check(report, f"import.{module_name}")
        assert missing_import["status"] == "fail"
        assert missing_import["detail"] == f"ModuleNotFoundError: {module_name}"


def test_environment_gate_rejects_tokenizer_dependency_conflict() -> None:
    report = check_environment(
        import_module=_importer(),
        distribution_version=_version_lookup(
            {"ftfy": "6.2.3", "wcwidth": "0.2.14"}
        ),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    assert _check(report, "version.ftfy")["status"] == "fail"
    assert _check(report, "version.wcwidth")["status"] == "fail"


def test_environment_gate_fails_when_pip_check_reports_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_pip_check() -> dict[str, object]:
        raise RuntimeError(
            "prettytable requires wcwidth>=0.3.5, but wcwidth 0.2.14 is installed"
        )

    monkeypatch.setattr(environment, "run_pip_check", broken_pip_check)
    report = check_environment(
        import_module=_importer(),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    dependency_check = _check(report, "pip.check")
    assert dependency_check["status"] == "fail"
    assert "prettytable requires wcwidth>=0.3.5" in str(dependency_check["detail"])


def test_environment_gate_fails_when_project_backbone_import_is_broken() -> None:
    module_name = "src.models.mit_mask2former.backbone"
    report = check_environment(
        import_module=_importer(missing={module_name}),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    failed_import = _check(report, f"import.{module_name}")
    assert failed_import["status"] == "fail"
    assert failed_import["detail"] == f"ModuleNotFoundError: {module_name}"


def test_environment_gate_rejects_setuptools_after_pkg_resources_removal() -> None:
    report = check_environment(
        import_module=_importer(),
        distribution_version=_version_lookup({"setuptools": "70.3.0"}),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    version_check = _check(report, "version.setuptools")
    assert version_check["status"] == "fail"
    assert "69.5.1" in str(version_check["detail"])


def test_environment_gate_imports_torch_cpp_extension_runtime_path() -> None:
    base_importer = _importer()

    def importer(name: str):
        if name == "torch.utils.cpp_extension":
            raise ImportError("cannot import name 'packaging' from 'pkg_resources'")
        return base_importer(name)

    report = check_environment(
        import_module=importer,
        distribution_version=_version_lookup({"setuptools": "69.5.1"}),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    runtime_import = _check(report, "import.torch.utils.cpp_extension")
    assert runtime_import["status"] == "fail"
    assert "cannot import name 'packaging'" in str(runtime_import["detail"])


def test_environment_gate_reports_openmmlab_version_assertion_without_crash() -> None:
    base_importer = _importer()

    def importer(name: str):
        if name == "mmdet":
            raise AssertionError("MMCV version is incompatible")
        return base_importer(name)

    report = check_environment(
        import_module=importer,
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    failed_import = _check(report, "import.mmdet")
    assert failed_import["status"] == "fail"
    assert "AssertionError: MMCV version is incompatible" == failed_import["detail"]


def test_environment_gate_rejects_mmcv_lite_and_incompatible_versions() -> None:
    lookup = _version_lookup(
        {
            "mmcv": "2.2.0",
            "mmcv-lite": "2.2.0",
            "mmdet": "3.2.0",
            "mmsegmentation": "1.2.1",
        }
    )

    report = check_environment(
        import_module=_importer(),
        distribution_version=lookup,
        python_version=(3, 10, 14),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    assert _check(report, "python.version")["status"] == "fail"
    assert _check(report, "version.mmcv")["status"] == "fail"
    assert _check(report, "version.mmdet")["status"] == "fail"
    assert _check(report, "version.mmsegmentation")["status"] == "fail"
    assert _check(report, "mmcv_distribution")["status"] == "fail"
    assert "mmcv-lite" in str(_check(report, "mmcv_distribution")["detail"])


def test_environment_gate_requires_cuda_l4_and_matching_nvidia_smi() -> None:
    report = check_environment(
        import_module=_importer(cuda=FakeCuda(name="NVIDIA A10")),
        distribution_version=_version_lookup(),
        python_version=(3, 11, 15),
        nvidia_smi=lambda: {"name": "NVIDIA L4", "driver_version": "550.54"},
        smoke_test=lambda *args: {},
    )

    assert report["status"] == "fail"
    assert _check(report, "cuda.l4_device")["status"] == "fail"
    assert _check(report, "cuda.nvidia_smi_match")["status"] == "fail"


def test_cli_emits_machine_readable_json_and_nonzero_on_failed_gate(capsys) -> None:
    failed_report = {
        "schema_version": "1.0",
        "status": "fail",
        "versions": {},
        "system": {},
        "checks": [
            {"name": "import.mmcv", "status": "fail", "detail": "not installed"}
        ],
    }

    exit_code = main(["--json"], checker=lambda: failed_report)

    captured = capsys.readouterr()
    assert exit_code == 2
    assert json.loads(captured.out) == failed_report
    assert captured.err == ""


def test_cli_human_output_lists_each_check_and_succeeds(capsys) -> None:
    passed_report = {
        "schema_version": "1.0",
        "status": "pass",
        "versions": {"mmcv": "2.1.0"},
        "system": {"gpu_name": "NVIDIA L4"},
        "checks": [
            {"name": "mmcv_compiled_ops", "status": "pass", "detail": "available"}
        ],
    }

    exit_code = main([], checker=lambda: passed_report)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "[PASS] mmcv_compiled_ops: available" in captured.out
    assert "[OK] MiT-Mask2Former environment gate passed" in captured.out


def test_nvidia_smi_query_parses_first_visible_device(monkeypatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(stdout="NVIDIA L4, 550.54\nNVIDIA L4, 550.54\n")

    monkeypatch.setattr(environment.subprocess, "run", fake_run)

    assert query_nvidia_smi() == {
        "name": "NVIDIA L4",
        "driver_version": "550.54",
    }


def test_nvidia_smi_query_returns_diagnostic_instead_of_raising(monkeypatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        raise subprocess.CalledProcessError(1, "nvidia-smi")

    monkeypatch.setattr(environment.subprocess, "run", fake_run)

    evidence = query_nvidia_smi()

    assert evidence["name"] is None
    assert evidence["driver_version"] is None
    assert "CalledProcessError" in str(evidence["error"])


def test_pip_check_runner_returns_clean_dependency_evidence(monkeypatch) -> None:
    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        assert command[-3:] == ["-m", "pip", "check"]
        assert kwargs["check"] is False
        return SimpleNamespace(
            returncode=0,
            stdout="No broken requirements found.\n",
            stderr="",
        )

    monkeypatch.setattr(environment.subprocess, "run", fake_run)

    assert REAL_RUN_PIP_CHECK() == {
        "returncode": 0,
        "output": "No broken requirements found.",
    }


def test_pip_check_runner_rejects_dependency_conflicts(monkeypatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            returncode=1,
            stdout="prettytable requires wcwidth>=0.3.5\n",
            stderr="",
        )

    monkeypatch.setattr(environment.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="prettytable requires wcwidth>=0.3.5"):
        REAL_RUN_PIP_CHECK()


class FakeTensor:
    """Tensor-shaped object that records whether backward was requested."""

    def __init__(
        self,
        shape: tuple[int, ...] = (),
        *,
        grad_targets: tuple["FakeTensor", ...] = (),
    ) -> None:
        self.shape = shape
        self.dtype = "torch.float32"
        self.grad = None
        self._grad_targets = grad_targets

    def float(self) -> "FakeTensor":
        return self

    def square(self) -> "FakeTensor":
        return self

    def mean(self) -> "FakeTensor":
        return self

    def backward(self) -> None:
        for target in self._grad_targets:
            target.grad = FakeTensor(target.shape)

    def all(self) -> "FakeTensor":
        return self

    def item(self) -> bool:
        return True


class FakeGenerator:
    def manual_seed(self, seed: int) -> "FakeGenerator":
        assert seed == 42
        return self


class FakeAttention:
    def __init__(self, **kwargs: object) -> None:
        assert kwargs == {
            "embed_dims": 8,
            "num_heads": 2,
            "num_levels": 1,
            "num_points": 2,
            "batch_first": True,
        }

    def to(self, *, device: object) -> "FakeAttention":
        assert device == "cuda:0"
        return self

    def eval(self) -> None:
        return None

    def __call__(self, **kwargs: FakeTensor) -> FakeTensor:
        assert kwargs["spatial_shapes"].shape == (1, 2)
        assert kwargs["level_start_index"].shape == (1,)
        assert kwargs["reference_points"].shape == (1, 2, 1, 2)
        return FakeTensor(
            (1, 2, 8),
            grad_targets=(kwargs["query"], kwargs["value"]),
        )


class FakeTorch:
    long = "torch.long"

    def __init__(self) -> None:
        self.cuda = SimpleNamespace(synchronize=self._synchronize)
        self.synchronised = False

    def device(self, name: str) -> str:
        return name

    def Generator(self, *, device: object) -> FakeGenerator:  # noqa: N802
        assert device == "cuda:0"
        return FakeGenerator()

    def randn(self, *shape: int, **kwargs: object) -> FakeTensor:
        assert kwargs["requires_grad"] is True
        return FakeTensor(shape)

    def tensor(self, values: list[object], **kwargs: object) -> FakeTensor:
        if values and isinstance(values[0], list):
            return FakeTensor((len(values), len(values[0])))
        return FakeTensor((len(values),))

    def rand(self, *shape: int, **kwargs: object) -> FakeTensor:
        return FakeTensor(shape)

    def isfinite(self, tensor: FakeTensor) -> FakeTensor:
        return tensor

    def _synchronize(self, device: object) -> None:
        assert device == "cuda:0"
        self.synchronised = True


def test_deformable_attention_smoke_runs_forward_backward_and_sync() -> None:
    torch_module = FakeTorch()

    evidence = run_deformable_attention_smoke(torch_module, FakeAttention)

    assert evidence == {
        "output_shape": [1, 2, 8],
        "output_dtype": "torch.float32",
        "finite_output": True,
        "finite_gradients": True,
    }
    assert torch_module.synchronised is True
