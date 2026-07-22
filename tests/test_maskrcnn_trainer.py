"""Tests for Track C Mask R-CNN training plumbing (no mmdet required)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.models.maskrcnn.trainer import (
    PRETRAINED_CHECKPOINT,
    STUB_MAX_ITERS,
    setup_cfg,
    train,
    train_phase,
    train_stub,
)


class _Node:
    """Attribute tree that auto-creates children, standing in for an mmengine Config."""

    def __getattr__(self, name):
        value = _Node()
        setattr(self, name, value)
        return value


def _fake_base_cfg() -> _Node:
    cfg = _Node()
    cfg.train_pipeline = [
        {"type": "LoadImageFromFile"},
        {"type": "Resize", "scale": (1333, 800), "keep_ratio": True},
        {"type": "RandomFlip", "prob": 0.5},
    ]
    cfg.test_pipeline = [
        {"type": "LoadImageFromFile"},
        {"type": "Resize", "scale": (1333, 800), "keep_ratio": True},
    ]
    return cfg


class FakeRunner:
    """Records the cfg it was built from and fakes a checkpoint on train()."""

    built_cfgs: list = []

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        FakeRunner.built_cfgs.append(cfg)

    def train(self) -> None:
        work_dir = Path(self.cfg.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = work_dir / "iter_50.pth"
        checkpoint.write_bytes(b"fake-weights")
        (work_dir / "last_checkpoint").write_text(str(checkpoint), encoding="utf-8")


@pytest.fixture()
def config() -> dict:
    with open("config.yaml", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


@pytest.fixture(autouse=True)
def _reset_fake_runner():
    FakeRunner.built_cfgs = []


def test_setup_cfg_phase1_uses_locked_frozen_backbone_budget(config, tmp_path):
    cfg = setup_cfg(
        config,
        phase=1,
        data_root="data/splits",
        work_dir=tmp_path,
        base_config_loader=_fake_base_cfg,
    )

    assert cfg.model.backbone.frozen_stages == 4
    assert cfg.train_cfg["max_iters"] == 5000
    assert cfg.optim_wrapper.optimizer["lr"] == 0.001
    assert cfg.optim_wrapper.optimizer["type"] == "SGD"
    assert cfg.optim_wrapper.optimizer["momentum"] == 0.9
    assert cfg.optim_wrapper.optimizer["weight_decay"] == 0.0001
    assert cfg.load_from == PRETRAINED_CHECKPOINT


def test_setup_cfg_phase2_unfreezes_backbone_for_20000_iters(config, tmp_path):
    cfg = setup_cfg(
        config,
        phase=2,
        data_root="data/splits",
        work_dir=tmp_path,
        base_config_loader=_fake_base_cfg,
    )

    assert cfg.model.backbone.frozen_stages == -1
    assert cfg.train_cfg["max_iters"] == 20000
    assert cfg.load_from is None


def test_setup_cfg_applies_locked_heads_thresholds_and_input_size(config, tmp_path):
    cfg = setup_cfg(
        config,
        phase=1,
        data_root="data/splits",
        work_dir=tmp_path,
        base_config_loader=_fake_base_cfg,
    )

    assert cfg.model.roi_head.bbox_head.num_classes == len(config["classes"])
    assert cfg.model.roi_head.mask_head.num_classes == len(config["classes"])
    assert cfg.model.train_cfg.rcnn.sampler.num == 512
    assert cfg.model.test_cfg.rcnn.score_thr == 0.05
    assert cfg.model.test_cfg.rcnn.nms.iou_threshold == 0.5
    assert cfg.train_dataloader.batch_size == 4
    assert cfg.train_dataloader.dataset.metainfo["classes"][0] == config["classes"][0]
    assert cfg.train_dataloader.dataset.metainfo["classes"][-1] == config["classes"][
        max(config["classes"])
    ]

    resize = next(
        transform
        for transform in cfg.train_dataloader.dataset.pipeline
        if transform["type"] == "Resize"
    )
    assert resize["scale"] == (640, 640)
    assert resize["keep_ratio"] is True


def test_setup_cfg_rejects_unknown_phase(config, tmp_path):
    with pytest.raises(ValueError):
        setup_cfg(
            config,
            phase=3,
            data_root="data/splits",
            work_dir=tmp_path,
            base_config_loader=_fake_base_cfg,
        )


def test_train_hands_phase1_checkpoint_to_phase2_and_exports_final(config, tmp_path):
    train(
        config,
        data_root="data/splits",
        work_dir=tmp_path,
        max_iters_override=50,
        runner_builder=FakeRunner,
        base_config_loader=_fake_base_cfg,
    )

    assert len(FakeRunner.built_cfgs) == 2
    cfg1, cfg2 = FakeRunner.built_cfgs
    assert cfg1.load_from == PRETRAINED_CHECKPOINT
    assert cfg2.load_from == str(tmp_path / "phase1" / "iter_50.pth")
    assert (tmp_path / "phase2" / "model_final.pth").is_file()


def test_train_phase_2_resumes_from_phase1_in_a_fresh_process(config, tmp_path):
    train_phase(
        config,
        1,
        data_root="data/splits",
        work_dir=tmp_path,
        max_iters_override=50,
        runner_builder=FakeRunner,
        base_config_loader=_fake_base_cfg,
    )
    FakeRunner.built_cfgs = []

    train_phase(
        config,
        2,
        data_root="data/splits",
        work_dir=tmp_path,
        max_iters_override=50,
        runner_builder=FakeRunner,
        base_config_loader=_fake_base_cfg,
    )

    (cfg2,) = FakeRunner.built_cfgs
    assert cfg2.load_from == str(tmp_path / "phase1" / "iter_50.pth")
    assert (tmp_path / "phase2" / "model_final.pth").is_file()


def test_train_phase_2_fails_clearly_without_phase1_output(config, tmp_path):
    with pytest.raises(FileNotFoundError):
        train_phase(
            config,
            2,
            data_root="data/splits",
            work_dir=tmp_path,
            runner_builder=FakeRunner,
            base_config_loader=_fake_base_cfg,
        )


def test_train_stub_runs_both_phases_on_stub_data_with_tiny_budget(config, tmp_path):
    train_stub(
        config,
        work_dir=tmp_path,
        runner_builder=FakeRunner,
        base_config_loader=_fake_base_cfg,
    )

    cfg1, cfg2 = FakeRunner.built_cfgs
    for cfg in (cfg1, cfg2):
        assert cfg.train_cfg["max_iters"] == STUB_MAX_ITERS
        assert cfg.train_dataloader.dataset.data_root == "data/stub"
        assert cfg.train_dataloader.dataset.ann_file == "instances.json"
