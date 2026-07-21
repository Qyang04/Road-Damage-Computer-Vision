"""Tests for strict MiT-B0 ImageNet checkpoint loading."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest  # type: ignore[reportMissingImports]
import torch

from scripts.check_mit_b0_pretrained import main
from src.models.mit_mask2former.pretrained import (
    MIT_B0_PRETRAINED_FILENAME,
    MIT_B0_PRETRAINED_SHA256,
    MIT_B0_PRETRAINED_TENSOR_COUNT,
    MIT_B0_PRETRAINED_URL,
    PretrainedRuntime,
    run_mit_b0_pretrained_gate,
    verify_mit_b0_checkpoint_file,
)


def _checkpoint_state(
    *,
    count: int = MIT_B0_PRETRAINED_TENSOR_COUNT,
    nonfinite: bool = False,
    wrong_shape: bool = False,
) -> OrderedDict[str, torch.Tensor]:
    state = OrderedDict(
        (f"tensor_{index}", torch.full((1,), float(index + 1)))
        for index in range(count)
    )
    if nonfinite:
        state["tensor_0"] = torch.tensor([float("nan")])
    if wrong_shape:
        state["tensor_0"] = torch.ones(2)
    return state


class FakeBackbone:
    def __init__(
        self,
        *,
        load_result: tuple[list[str], list[str]] = ([], []),
        initial_matches: bool = False,
    ) -> None:
        self.state = OrderedDict(
            (key, value.clone() if initial_matches else torch.zeros_like(value))
            for key, value in _checkpoint_state().items()
        )
        self.load_result = load_result
        self.init_called = False
        self.device: object | None = None
        self.eval_called = False

    def init_weights(self) -> None:
        self.init_called = True

    def state_dict(self) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict((key, value.clone()) for key, value in self.state.items())

    def load_state_dict(
        self,
        state: OrderedDict[str, torch.Tensor],
        *,
        strict: bool,
    ) -> SimpleNamespace:
        assert strict is True
        self.state = OrderedDict((key, value.clone()) for key, value in state.items())
        return SimpleNamespace(
            missing_keys=self.load_result[0],
            unexpected_keys=self.load_result[1],
        )

    def to(self, *, device: object) -> "FakeBackbone":
        self.device = device
        return self

    def eval(self) -> "FakeBackbone":
        self.eval_called = True
        return self

    def __call__(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        batch, _, height, width = inputs.shape
        return [
            torch.ones(batch, 32, height // 4, width // 4),
            torch.ones(batch, 64, height // 8, width // 8),
            torch.ones(batch, 160, height // 16, width // 16),
            torch.ones(batch, 256, height // 32, width // 32),
        ]


def _write_checkpoint(
    path: Path,
    state: Any,
) -> str:
    torch.save(state, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime(
    checkpoint_hash: str,
    *,
    model: FakeBackbone | None = None,
) -> tuple[PretrainedRuntime, FakeBackbone]:
    backbone = model or FakeBackbone()
    return (
        PretrainedRuntime(
            torch=torch,
            build_backbone=lambda: backbone,
            expected_sha256=checkpoint_hash,
        ),
        backbone,
    )


def test_official_pretrained_provenance_is_frozen() -> None:
    assert MIT_B0_PRETRAINED_FILENAME == "mit_b0_20220624-7e0fe6dd.pth"
    assert MIT_B0_PRETRAINED_URL == (
        "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/"
        "mit_b0_20220624-7e0fe6dd.pth"
    )
    assert MIT_B0_PRETRAINED_SHA256 == (
        "7e0fe6dd43f88b9f7f718ddeec691f00711490058ea17882d9027c822f2f48a8"
    )
    assert MIT_B0_PRETRAINED_TENSOR_COUNT == 160


def test_checkpoint_file_verifier_returns_frozen_provenance(tmp_path: Path) -> None:
    checkpoint = tmp_path / MIT_B0_PRETRAINED_FILENAME
    checkpoint.write_bytes(b"checkpoint fixture")
    expected_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    assert verify_mit_b0_checkpoint_file(
        checkpoint,
        expected_sha256=expected_hash,
    ) == {
        "path": str(checkpoint.resolve()),
        "filename": MIT_B0_PRETRAINED_FILENAME,
        "source_url": MIT_B0_PRETRAINED_URL,
        "sha256": expected_hash,
        "bytes": checkpoint.stat().st_size,
    }


def test_pretrained_gate_strictly_loads_and_runs_features(tmp_path: Path) -> None:
    checkpoint = tmp_path / MIT_B0_PRETRAINED_FILENAME
    checkpoint_hash = _write_checkpoint(checkpoint, _checkpoint_state())
    runtime, backbone = _runtime(checkpoint_hash)

    report = run_mit_b0_pretrained_gate(
        checkpoint,
        runtime=runtime,
        device="cpu",
        image_height=128,
        image_width=160,
    )

    assert report["status"] == "pass"
    assert report["checkpoint"] == {
        "path": str(checkpoint.resolve()),
        "filename": MIT_B0_PRETRAINED_FILENAME,
        "source_url": MIT_B0_PRETRAINED_URL,
        "sha256": checkpoint_hash,
        "bytes": checkpoint.stat().st_size,
        "tensor_count": 160,
    }
    assert report["loading"] == {
        "model_tensor_count": 160,
        "loaded_tensor_count": 160,
        "changed_tensor_count": 160,
        "missing_keys": [],
        "unexpected_keys": [],
        "strict": True,
        "finite": True,
    }
    assert report["fixture"] == {
        "device": "cpu",
        "input_shape": [1, 3, 128, 160],
        "feature_shapes": [
            [1, 32, 32, 40],
            [1, 64, 16, 20],
            [1, 160, 8, 10],
            [1, 256, 4, 5],
        ],
    }
    assert backbone.init_called is True
    assert backbone.eval_called is True


def test_pretrained_gate_rejects_hash_before_loading(tmp_path: Path) -> None:
    checkpoint = tmp_path / "wrong.pth"
    _write_checkpoint(checkpoint, _checkpoint_state())
    build_called = False

    def build() -> FakeBackbone:
        nonlocal build_called
        build_called = True
        return FakeBackbone()

    runtime = PretrainedRuntime(
        torch=torch,
        build_backbone=build,
        expected_sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="SHA-256"):
        run_mit_b0_pretrained_gate(checkpoint, runtime=runtime)
    assert build_called is False


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (_checkpoint_state(count=159), "160 tensor entries"),
        (_checkpoint_state(wrong_shape=True), "shape mismatch"),
        (_checkpoint_state(nonfinite=True), "non-finite"),
        ([torch.ones(1)], "mapping"),
    ],
)
def test_pretrained_gate_rejects_invalid_checkpoint_content(
    tmp_path: Path,
    state: Any,
    message: str,
) -> None:
    checkpoint = tmp_path / "invalid.pth"
    checkpoint_hash = _write_checkpoint(checkpoint, state)
    runtime, _ = _runtime(checkpoint_hash)

    with pytest.raises((TypeError, ValueError), match=message):
        run_mit_b0_pretrained_gate(checkpoint, runtime=runtime)


def test_pretrained_gate_rejects_no_effect_load(tmp_path: Path) -> None:
    checkpoint = tmp_path / "same.pth"
    checkpoint_hash = _write_checkpoint(checkpoint, _checkpoint_state())
    runtime, _ = _runtime(
        checkpoint_hash,
        model=FakeBackbone(initial_matches=True),
    )

    with pytest.raises(RuntimeError, match="did not change"):
        run_mit_b0_pretrained_gate(checkpoint, runtime=runtime)


def test_pretrained_gate_rejects_loader_key_drift(tmp_path: Path) -> None:
    checkpoint = tmp_path / "keys.pth"
    checkpoint_hash = _write_checkpoint(checkpoint, _checkpoint_state())
    runtime, _ = _runtime(
        checkpoint_hash,
        model=FakeBackbone(load_result=(["missing"], ["unexpected"])),
    )

    with pytest.raises(RuntimeError, match="strict load reported"):
        run_mit_b0_pretrained_gate(checkpoint, runtime=runtime)


def test_pretrained_gate_rejects_missing_file_and_bad_size(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run_mit_b0_pretrained_gate(tmp_path / "missing.pth")

    checkpoint = tmp_path / "fixture.pth"
    checkpoint_hash = _write_checkpoint(checkpoint, _checkpoint_state())
    runtime, _ = _runtime(checkpoint_hash)
    with pytest.raises(ValueError, match="at least 64 and divisible by 32"):
        run_mit_b0_pretrained_gate(
            checkpoint,
            runtime=runtime,
            image_height=100,
        )


def test_pretrained_cli_writes_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"fixture")
    output = tmp_path / "report.json"

    def runner(*args: Any, **kwargs: Any) -> dict[str, object]:
        assert args == (checkpoint,)
        assert kwargs == {
            "device": "cpu",
            "image_height": 128,
            "image_width": 160,
        }
        return {
            "status": "pass",
            "checkpoint": {"sha256": "abc", "tensor_count": 160},
            "loading": {
                "changed_tensor_count": 150,
                "missing_keys": [],
                "unexpected_keys": [],
            },
            "fixture": {"feature_shapes": [[1, 32, 32, 40]]},
        }

    assert (
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
            ],
            runner=runner,
        )
        == 0
    )
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "pass"
    assert "[OK] MiT-B0 pretrained checkpoint gate passed" in capsys.readouterr().out


def test_pretrained_cli_returns_two_on_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(*args: Any, **kwargs: Any) -> dict[str, object]:
        raise RuntimeError("load failed")

    assert main(["--checkpoint", str(tmp_path / "missing.pth")], runner=fail) == 2
    assert capsys.readouterr().err == "ERROR: RuntimeError: load failed\n"
