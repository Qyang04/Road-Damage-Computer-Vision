"""Tests for the common instance-segmentation evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluation.instance_segmentation import (
    build_predictor,
    evaluate_instance_segmenter,
    main,
)
from src.pipeline.schemas import DetectionResult


class FakePredictor:
    """Return deterministic masks based on the fixture image intensity."""

    def __init__(self, *, invalid_shape: bool = False) -> None:
        self.invalid_shape = invalid_shape
        self.calls: list[int] = []

    def predict_frame(self, frame: np.ndarray) -> list[DetectionResult]:
        image_marker = int(frame[0, 0, 0])
        self.calls.append(image_marker)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if image_marker == 10:
            mask[2:10, 2:10] = 1
            class_id = 0
            confidence = 0.9
        else:
            mask[1:4, 1:4] = 1
            class_id = 1
            confidence = 0.4
        if self.invalid_shape:
            mask = mask[:-1]
        return [
            DetectionResult(
                bbox=(1.0, 1.0, 10.0, 10.0),
                class_id=class_id,
                class_name=("Pothole", "Patch")[class_id],
                confidence=confidence,
                mask_area=int(mask.sum()),
                mask=mask,
                severity={},
            )
        ]


class FakeEmptyPredictor:
    def predict_frame(self, frame: np.ndarray) -> list[DetectionResult]:
        return []


class FakeDeviceProbe:
    device_name = "Fake L4"

    def __init__(self) -> None:
        self.sync_calls = 0
        self.reset_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1

    def reset_peak_memory(self) -> None:
        self.reset_calls += 1

    def peak_memory_mib(self) -> float:
        return 321.5


class SequenceClock:
    def __init__(self, values: list[float]) -> None:
        self._values = iter(values)

    def __call__(self) -> float:
        return next(self._values)


def test_common_evaluator_writes_complete_comparable_report(tmp_path: Path) -> None:
    split_root, config = _write_fixture(tmp_path)
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "evaluation"
    predictor = FakePredictor()
    device_probe = FakeDeviceProbe()

    report = evaluate_instance_segmenter(
        predictor,
        model_name="mit-b0-mask2former",
        checkpoint_path=checkpoint,
        config=config,
        split_root=split_root,
        output_dir=output_dir,
        dataset_name="tiny-six-class-compatible-fixture",
        operating_point={"score_threshold": 0.05, "max_instances": 100},
        warmup_images=1,
        gallery_size=2,
        device_probe=device_probe,
        clock=SequenceClock([1.0, 1.01, 2.0, 2.02]),
    )

    assert report["dataset"]["images_evaluated"] == 2
    assert report["dataset"]["category_ids_by_class"] == {
        "Pothole": 7,
        "Patch": 9,
    }
    assert report["operating_point_metrics"] == {
        "tp": 1,
        "fp": 1,
        "fn": 0,
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(1.0),
        "f1": pytest.approx(2 / 3),
        "mean_iou": pytest.approx(1.0),
        "per_class_tp": {"Pothole": 1, "Patch": 0},
        "per_class_fp": {"Pothole": 0, "Patch": 1},
        "per_class_fn": {"Pothole": 0, "Patch": 0},
    }
    assert report["coco_mask_metrics"]["mask_mAP50"] == pytest.approx(1.0)
    assert report["coco_mask_metrics"]["mask_mAP50_95"] == pytest.approx(1.0)
    assert report["coco_mask_metrics"]["per_class"]["Pothole"]["mask_AP50"] == (
        pytest.approx(1.0)
    )
    assert report["coco_mask_metrics"]["per_class"]["Patch"]["mask_AP50"] is None
    assert report["negative_images"] == {
        "count": 1,
        "false_positive_predictions": 1,
        "false_positives_per_negative_image": 1.0,
    }
    assert report["runtime"]["warmup_images"] == 1
    assert report["runtime"]["timed_images"] == 2
    assert report["runtime"]["mean_latency_ms"] == pytest.approx(15.0)
    assert report["runtime"]["median_latency_ms"] == pytest.approx(15.0)
    assert report["runtime"]["p95_latency_ms"] == pytest.approx(19.5)
    assert report["runtime"]["fps_batch1"] == pytest.approx(1000 / 15)
    assert report["runtime"]["peak_vram_mib"] == pytest.approx(321.5)
    assert report["runtime"]["device_name"] == "Fake L4"
    assert device_probe.reset_calls == 1
    assert device_probe.sync_calls == 6

    report_path = output_dir / "evaluation_report.json"
    predictions_path = output_dir / "coco_predictions.json"
    gallery_manifest_path = output_dir / "qualitative" / "manifest.json"
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert json.loads(predictions_path.read_text(encoding="utf-8"))["annotations"]
    gallery_manifest = json.loads(gallery_manifest_path.read_text(encoding="utf-8"))
    assert gallery_manifest["image_ids"] == [1, 2]
    assert gallery_manifest["selection"]["negative_images"] == [2]
    assert len(list((output_dir / "qualitative").glob("*.jpg"))) == 2

    # The first image is called once for warmup and once for measured inference.
    assert predictor.calls == [10, 10, 20]


def test_common_evaluator_rejects_dataset_class_contract_mismatch(
    tmp_path: Path,
) -> None:
    split_root, config = _write_fixture(tmp_path)
    config["classes"] = {0: "Pothole", 1: "Manhole"}
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(ValueError, match="class contract"):
        evaluate_instance_segmenter(
            FakePredictor(),
            model_name="test",
            checkpoint_path=checkpoint,
            config=config,
            split_root=split_root,
            output_dir=tmp_path / "evaluation",
            dataset_name="mismatch",
            warmup_images=0,
            gallery_size=0,
            device_probe=FakeDeviceProbe(),
            clock=SequenceClock([1.0, 1.01, 2.0, 2.02]),
        )


def test_common_evaluator_handles_a_checkpoint_with_no_predictions(
    tmp_path: Path,
) -> None:
    split_root, config = _write_fixture(tmp_path)
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")

    report = evaluate_instance_segmenter(
        FakeEmptyPredictor(),
        model_name="empty-model",
        checkpoint_path=checkpoint,
        config=config,
        split_root=split_root,
        output_dir=tmp_path / "evaluation",
        dataset_name="empty-prediction-fixture",
        warmup_images=0,
        gallery_size=0,
        device_probe=FakeDeviceProbe(),
        clock=SequenceClock([1.0, 1.01, 2.0, 2.02]),
    )

    assert report["operating_point_metrics"]["tp"] == 0
    assert report["operating_point_metrics"]["fp"] == 0
    assert report["operating_point_metrics"]["fn"] == 1
    assert report["coco_mask_metrics"]["mask_mAP50"] == pytest.approx(0.0)
    assert report["coco_mask_metrics"]["per_class"]["Patch"]["mask_AP50"] is None


def test_common_evaluator_rejects_prediction_mask_at_wrong_resolution(
    tmp_path: Path,
) -> None:
    split_root, config = _write_fixture(tmp_path)
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(ValueError, match="original image shape"):
        evaluate_instance_segmenter(
            FakePredictor(invalid_shape=True),
            model_name="test",
            checkpoint_path=checkpoint,
            config=config,
            split_root=split_root,
            output_dir=tmp_path / "evaluation",
            dataset_name="invalid-mask",
            warmup_images=0,
            gallery_size=0,
            device_probe=FakeDeviceProbe(),
            clock=SequenceClock([1.0, 1.01]),
            max_images=1,
        )


def test_cli_requires_explicit_full_held_out_test_evaluation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "classes:\n  0: Pothole\nevaluation:\n"
        "  mask_iou_match_threshold: 0.5\n",
        encoding="utf-8",
    )
    common_args = [
        "--model",
        "yolov11-seg",
        "--weights",
        str(tmp_path / "missing.pt"),
        "--config",
        str(config_path),
        "--split-root",
        str(tmp_path / "test"),
        "--output-dir",
        str(tmp_path / "output"),
    ]

    assert main(common_args) == 2
    assert "requires --final-test" in capsys.readouterr().err

    assert main(common_args + ["--final-test", "--max-images", "1"]) == 2
    assert "cannot use --max-images" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("model_name", "target", "expected_operating_point"),
    [
        (
            "yolov11-seg",
            "src.models.yolov11.predictor.YOLOv11Predictor",
            {"confidence_threshold": 0.25, "nms_iou_threshold": 0.5},
        ),
        (
            "maskrcnn",
            "src.models.maskrcnn.predictor.MaskRCNNPredictor",
            {
                "score_threshold": 0.05,
                "nms_iou_threshold": 0.5,
                "max_instances": 100,
            },
        ),
        (
            "mit-mask2former",
            "src.models.mit_mask2former.predictor.MiTMask2FormerPredictor",
            {
                "score_threshold": 0.05,
                "max_instances": 100,
                "validation_fp16": True,
            },
        ),
    ],
)
def test_predictor_factory_is_lazy_and_records_operating_point(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    target: str,
    expected_operating_point: dict,
) -> None:
    calls: list[tuple[tuple, dict]] = []

    class FakeBuiltPredictor:
        def __init__(self, *args, **kwargs) -> None:
            calls.append((args, kwargs))

    monkeypatch.setattr(target, FakeBuiltPredictor)
    config = {
        "yolov11": {
            "conf_threshold": 0.25,
            "iou_threshold": 0.5,
            "device": 0,
        },
        "maskrcnn": {
            "score_threshold": 0.05,
            "nms_threshold": 0.5,
            "device": 0,
        },
        "mit_mask2former": {
            "score_threshold": 0.05,
            "validation_fp16": True,
            "device": 0,
        },
    }

    predictor, operating_point = build_predictor(
        model_name,
        "model.weights",
        config,
        device="cuda:3",
    )

    assert isinstance(predictor, FakeBuiltPredictor)
    assert operating_point == expected_operating_point
    if model_name == "yolov11-seg":
        assert calls[0][0][1]["yolov11"]["device"] == "cuda:3"
    else:
        assert calls[0][1]["device"] == "cuda:3"


def test_predictor_factory_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="unsupported model"):
        build_predictor("unknown", "model.weights", {})


def test_cli_success_path_reports_metrics_without_running_real_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "classes:\n  0: Pothole\n"
        "evaluation:\n  mask_iou_match_threshold: 0.5\n"
        "mit_mask2former:\n  device: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "src.evaluation.instance_segmentation.build_predictor",
        lambda *args, **kwargs: (object(), {"score_threshold": 0.05}),
    )
    monkeypatch.setattr(
        "src.evaluation.instance_segmentation.TorchDeviceProbe",
        lambda device: object(),
    )
    monkeypatch.setattr(
        "src.evaluation.instance_segmentation.evaluate_instance_segmenter",
        lambda *args, **kwargs: {
            "coco_mask_metrics": {
                "mask_mAP50": 0.1,
                "mask_mAP50_95": 0.05,
            },
            "runtime": {"fps_batch1": 12.5},
            "artifacts": {"report": "evaluation_report.json"},
        },
    )

    exit_code = main(
        [
            "--model",
            "mit-mask2former",
            "--weights",
            "model.pth",
            "--config",
            str(config_path),
            "--split-root",
            str(tmp_path / "val"),
            "--output-dir",
            str(tmp_path / "output"),
        ]
    )

    assert exit_code == 0
    assert "mask_mAP50=0.1" in capsys.readouterr().out


def _write_fixture(tmp_path: Path) -> tuple[Path, dict]:
    split_root = tmp_path / "val"
    image_dir = split_root / "images"
    image_dir.mkdir(parents=True)
    assert cv2.imwrite(
        str(image_dir / "positive.jpg"),
        np.full((16, 16, 3), 10, dtype=np.uint8),
    )
    assert cv2.imwrite(
        str(image_dir / "negative.jpg"),
        np.full((16, 16, 3), 20, dtype=np.uint8),
    )
    annotations = {
        "images": [
            {
                "id": 1,
                "file_name": "positive.jpg",
                "width": 16,
                "height": 16,
            },
            {
                "id": 2,
                "file_name": "negative.jpg",
                "width": 16,
                "height": 16,
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 7,
                "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]],
                "area": 64,
                "bbox": [2, 2, 8, 8],
                "iscrowd": 0,
            }
        ],
        "categories": [
            {"id": 7, "name": "Pothole", "supercategory": "damage"},
            {"id": 9, "name": "Patch", "supercategory": "damage"},
        ],
    }
    (split_root / "annotations.json").write_text(
        json.dumps(annotations),
        encoding="utf-8",
    )
    config = {
        "classes": {0: "Pothole", 1: "Patch"},
        "evaluation": {"mask_iou_match_threshold": 0.5},
    }
    return split_root, config
