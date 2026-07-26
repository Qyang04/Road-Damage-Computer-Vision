"""Evaluate any shared instance-segmentation predictor on a COCO split."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2  # type: ignore[reportMissingImports]
import numpy as np
import yaml
from pycocotools.coco import COCO  # type: ignore[reportMissingModuleSource]

from src.pipeline.schemas import DetectionResult

from .coco_metrics import (
    CategoryContract,
    build_category_contract,
    encode_prediction,
    evaluate_coco_masks,
    ground_truths_for_image,
)
from .metrics import confusion_matrix_from_detections, match_detections
from .profiling import (
    TorchDeviceProbe,
    checkpoint_evidence,
    parameter_count,
    summarize_inference_times,
)
from .qualitative import select_review_manifest, write_qualitative_gallery


def evaluate_instance_segmenter(
    predictor: Any,
    *,
    model_name: str,
    checkpoint_path: str | Path,
    config: Mapping[str, Any],
    split_root: str | Path,
    output_dir: str | Path,
    dataset_name: str,
    operating_point: Mapping[str, Any] | None = None,
    max_images: int | None = None,
    warmup_images: int = 10,
    gallery_size: int = 20,
    device_probe: Any | None = None,
    clock: Callable[[], float] = time.perf_counter,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run comparable mask, operating-point, runtime, and visual evaluation."""

    if not model_name.strip():
        raise ValueError("model name cannot be empty")
    if not dataset_name.strip():
        raise ValueError("dataset name cannot be empty")
    if warmup_images < 0:
        raise ValueError("warmup image count cannot be negative")
    if max_images is not None and max_images <= 0:
        raise ValueError("max_images must be positive when provided")

    split_path = Path(split_root).expanduser().resolve()
    annotation_path = split_path / "annotations.json"
    image_dir = split_path / "images"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"COCO annotations not found: {annotation_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"split image directory not found: {image_dir}")

    output_path = Path(output_dir).expanduser().resolve()
    report_path = output_path / "evaluation_report.json"
    if report_path.exists() and not overwrite:
        raise FileExistsError(
            f"evaluation report already exists: {report_path}; use overwrite explicitly"
        )

    class_names = _class_names(config)
    coco = COCO(str(annotation_path))
    contract = build_category_contract(coco, class_names)
    image_ids = sorted(int(image_id) for image_id in coco.getImgIds())
    if max_images is not None:
        image_ids = image_ids[:max_images]
    if not image_ids:
        raise ValueError("evaluation split contains no selected images")

    iou_threshold = _iou_threshold(config)
    review_selection = select_review_manifest(
        coco,
        image_ids,
        contract,
        limit=min(gallery_size, len(image_ids)),
    )
    review_ids = set(review_selection["image_ids"])
    selected_image_info = {
        int(info["id"]): info for info in coco.loadImgs(image_ids)
    }

    probe = device_probe or TorchDeviceProbe(_device_from_config(config, model_name))
    actual_warmup = min(warmup_images, len(image_ids))
    for image_id in image_ids[:actual_warmup]:
        frame = _load_frame(image_dir, selected_image_info[image_id])
        probe.synchronize()
        predictor.predict_frame(frame)
        probe.synchronize()
    probe.reset_peak_memory()

    accumulator = _MetricAccumulator(len(class_names))
    coco_predictions: list[dict[str, Any]] = []
    inference_times: list[float] = []
    review_records: list[dict[str, Any]] = []
    negative_image_count = 0
    negative_false_positives = 0

    for image_id in image_ids:
        image_info = selected_image_info[image_id]
        frame = _load_frame(image_dir, image_info)
        probe.synchronize()
        start = clock()
        raw_predictions = predictor.predict_frame(frame)
        probe.synchronize()
        elapsed = clock() - start
        if elapsed <= 0:
            raise RuntimeError("timed inference did not produce a positive duration")
        inference_times.append(float(elapsed))

        predictions, encoded = _validate_and_encode_predictions(
            raw_predictions,
            image_id=image_id,
            image_shape=(int(frame.shape[0]), int(frame.shape[1])),
            contract=contract,
        )
        coco_predictions.extend(encoded)
        ground_truths = ground_truths_for_image(coco, image_id, contract)
        accumulator.add(predictions, ground_truths, iou_threshold=iou_threshold)
        if not ground_truths:
            negative_image_count += 1
            negative_false_positives += len(predictions)

        if image_id in review_ids:
            review_records.append(
                {
                    "image_id": image_id,
                    "file_name": image_info["file_name"],
                    "frame": frame,
                    "predictions": list(raw_predictions),
                    "ground_truths": ground_truths,
                }
            )

    coco_metrics = evaluate_coco_masks(
        coco,
        coco_predictions,
        image_ids=image_ids,
        contract=contract,
    )
    runtime = summarize_inference_times(
        inference_times,
        warmup_images=actual_warmup,
        device_name=str(probe.device_name),
        peak_vram_mib=probe.peak_memory_mib(),
    )
    operating_metrics, confusion = accumulator.finalize(class_names)

    output_path.mkdir(parents=True, exist_ok=True)
    qualitative_dir = output_path / "qualitative"
    review_by_id = {int(record["image_id"]): record for record in review_records}
    ordered_review_records = [
        review_by_id[image_id]
        for image_id in review_selection["image_ids"]
        if image_id in review_by_id
    ]
    gallery_manifest = write_qualitative_gallery(
        ordered_review_records,
        selection=review_selection,
        class_names=class_names,
        output_dir=qualitative_dir,
        iou_threshold=iou_threshold,
    )
    predictions_path = output_path / "coco_predictions.json"
    _write_json(
        predictions_path,
        {
            "images": [
                {
                    key: info[key]
                    for key in ("id", "file_name", "width", "height")
                }
                for info in coco.loadImgs(image_ids)
            ],
            "categories": coco.loadCats(list(contract.model_to_category)),
            "annotations": coco_predictions,
        },
    )

    checkpoint = checkpoint_evidence(checkpoint_path)
    report = {
        "schema_version": 1,
        "model": {
            "name": model_name,
            "checkpoint": checkpoint,
            "parameter_count": parameter_count(getattr(predictor, "model", None)),
        },
        "dataset": {
            "name": dataset_name,
            "split_root": str(split_path),
            "annotations": str(annotation_path),
            "annotation_sha256": _sha256(annotation_path),
            "images_evaluated": len(image_ids),
            "classes": list(class_names),
            "category_ids_by_class": contract.category_ids_by_class,
            "max_images": max_images,
        },
        "operating_point": dict(operating_point or {}),
        "mask_iou_match_threshold": iou_threshold,
        "coco_mask_metrics": coco_metrics,
        "operating_point_metrics": operating_metrics,
        "negative_images": {
            "count": negative_image_count,
            "false_positive_predictions": negative_false_positives,
            "false_positives_per_negative_image": (
                negative_false_positives / negative_image_count
                if negative_image_count
                else None
            ),
        },
        "confusion": confusion,
        "runtime": runtime,
        "qualitative": {
            "manifest": str(qualitative_dir / "manifest.json"),
            "images": len(gallery_manifest["images"]),
            "selection_method": review_selection["method"],
        },
        "artifacts": {
            "report": str(report_path),
            "coco_predictions": str(predictions_path),
            "qualitative_dir": str(qualitative_dir),
        },
    }
    _write_json(report_path, report)
    return report


class _MetricAccumulator:
    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.matched_iou_sum = 0.0
        self.per_class_tp: defaultdict[int, int] = defaultdict(int)
        self.per_class_fp: defaultdict[int, int] = defaultdict(int)
        self.per_class_fn: defaultdict[int, int] = defaultdict(int)
        self.confusion = np.zeros(
            (num_classes + 1, num_classes + 1),
            dtype=np.int64,
        )

    def add(
        self,
        predictions: list[dict[str, Any]],
        ground_truths: list[dict[str, Any]],
        *,
        iou_threshold: float,
    ) -> None:
        matched = match_detections(
            predictions,
            ground_truths,
            iou_threshold=iou_threshold,
        )
        self.tp += int(matched["tp"])
        self.fp += int(matched["fp"])
        self.fn += int(matched["fn"])
        self.matched_iou_sum += float(matched["mean_iou"]) * int(matched["tp"])
        _merge_counts(self.per_class_tp, matched["per_class_tp"])
        _merge_counts(self.per_class_fp, matched["per_class_fp"])
        _merge_counts(self.per_class_fn, matched["per_class_fn"])
        confusion = confusion_matrix_from_detections(
            predictions,
            ground_truths,
            num_classes=self.num_classes,
            iou_threshold=iou_threshold,
        )
        self.confusion += confusion["matrix"]

    def finalize(
        self,
        class_names: Sequence[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        metrics = {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_iou": self.matched_iou_sum / self.tp if self.tp else 0.0,
            "per_class_tp": _named_counts(self.per_class_tp, class_names),
            "per_class_fp": _named_counts(self.per_class_fp, class_names),
            "per_class_fn": _named_counts(self.per_class_fn, class_names),
        }
        confusion = {
            "labels": list(class_names) + ["background"],
            "matrix": self.confusion.tolist(),
        }
        return metrics, confusion


def _validate_and_encode_predictions(
    detections: Sequence[DetectionResult],
    *,
    image_id: int,
    image_shape: tuple[int, int],
    contract: CategoryContract,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matching: list[dict[str, Any]] = []
    encoded: list[dict[str, Any]] = []
    for detection in detections:
        if not isinstance(detection, DetectionResult):
            raise TypeError("predictor must return DetectionResult objects")
        matching_record, coco_record = encode_prediction(
            detection,
            image_id=image_id,
            image_shape=image_shape,
            contract=contract,
        )
        matching.append(matching_record)
        encoded.append(coco_record)
    return matching, encoded


def _class_names(config: Mapping[str, Any]) -> tuple[str, ...]:
    classes = config.get("classes")
    if not isinstance(classes, Mapping) or not classes:
        raise ValueError("config.classes must be a non-empty mapping")
    try:
        ordered = sorted(classes.items(), key=lambda item: int(item[0]))
    except (TypeError, ValueError) as exc:
        raise ValueError("config.classes keys must be integer-like") from exc
    expected_ids = list(range(len(ordered)))
    observed_ids = [int(class_id) for class_id, _ in ordered]
    if observed_ids != expected_ids:
        raise ValueError("config.classes IDs must be contiguous from zero")
    return tuple(str(name) for _, name in ordered)


def _iou_threshold(config: Mapping[str, Any]) -> float:
    evaluation = config.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("config.evaluation must be a mapping")
    value = evaluation.get("mask_iou_match_threshold")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("mask IoU match threshold must be numeric")
    threshold = float(value)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("mask IoU match threshold must be in (0, 1]")
    return threshold


def _load_frame(image_dir: Path, image_info: Mapping[str, Any]) -> np.ndarray:
    image_path = image_dir / str(image_info["file_name"])
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"failed to read evaluation image: {image_path}")
    expected = (int(image_info["height"]), int(image_info["width"]))
    if frame.shape[:2] != expected:
        raise ValueError(
            f"image dimensions disagree with COCO metadata for {image_path}; "
            f"expected {expected}, observed {frame.shape[:2]}"
        )
    return frame


def _device_from_config(config: Mapping[str, Any], model_name: str) -> str:
    section_name = {
        "yolov11-seg": "yolov11",
        "maskrcnn": "maskrcnn",
        "mit-mask2former": "mit_mask2former",
        "mit-b0-mask2former": "mit_mask2former",
    }.get(model_name, "mit_mask2former")
    section = config.get(section_name)
    value = section.get("device", 0) if isinstance(section, Mapping) else 0
    if isinstance(value, int) and not isinstance(value, bool):
        return f"cuda:{value}"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"invalid device in config.{section_name}")


def _merge_counts(
    destination: defaultdict[int, int],
    source: Mapping[Any, Any],
) -> None:
    for key, value in source.items():
        destination[int(key)] += int(value)


def _named_counts(
    counts: Mapping[int, int],
    class_names: Sequence[str],
) -> dict[str, int]:
    return {
        class_name: int(counts.get(class_id, 0))
        for class_id, class_name in enumerate(class_names)
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_predictor(
    model_name: str,
    weights_path: str | Path,
    config: Mapping[str, Any],
    *,
    device: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a predictor lazily so each model can use its own environment."""

    project_config = copy.deepcopy(dict(config))
    if model_name == "yolov11-seg":
        from src.models.yolov11.predictor import YOLOv11Predictor

        if device is not None:
            project_config["yolov11"]["device"] = device
        predictor = YOLOv11Predictor(weights_path, project_config)
        section = project_config["yolov11"]
        return predictor, {
            "confidence_threshold": float(section["conf_threshold"]),
            "nms_iou_threshold": float(section["iou_threshold"]),
        }
    if model_name == "maskrcnn":
        from src.models.maskrcnn.predictor import MaskRCNNPredictor

        predictor = MaskRCNNPredictor(
            weights_path,
            project_config,
            device=device,
        )
        section = project_config["maskrcnn"]
        return predictor, {
            "score_threshold": float(section["score_threshold"]),
            "nms_iou_threshold": float(section["nms_threshold"]),
            "max_instances": 100,
        }
    if model_name == "mit-mask2former":
        from src.models.mit_mask2former.predictor import MiTMask2FormerPredictor

        predictor = MiTMask2FormerPredictor(
            weights_path,
            project_config,
            device=device,
        )
        section = project_config["mit_mask2former"]
        return predictor, {
            "score_threshold": float(section["score_threshold"]),
            "max_instances": 100,
            "validation_fp16": bool(section.get("validation_fp16", False)),
        }
    raise ValueError(f"unsupported model: {model_name}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=("yolov11-seg", "maskrcnn", "mit-mask2former"),
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split-root", default="data/splits/val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--warmup-images", type=int, default=10)
    parser.add_argument("--gallery-size", type=int, default=20)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Explicit acknowledgement required when --split-root is the test split.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
        config_path = Path(args.config)
        config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config_payload, Mapping):
            raise ValueError("project config root must be a mapping")
        split_root = Path(args.split_root)
        if split_root.name.lower() == "test" and not args.final_test:
            raise ValueError(
                "held-out test evaluation requires --final-test; "
                "use the validation split while verifying the evaluator"
            )
        if split_root.name.lower() == "test" and args.max_images is not None:
            raise ValueError(
                "held-out test evaluation cannot use --max-images; "
                "evaluate the complete frozen split"
            )
        predictor, operating_point = build_predictor(
            args.model,
            args.weights,
            config_payload,
            device=args.device,
        )
        device = args.device or _device_from_config(config_payload, args.model)
        report = evaluate_instance_segmenter(
            predictor,
            model_name=args.model,
            checkpoint_path=args.weights,
            config=config_payload,
            split_root=split_root,
            output_dir=args.output_dir,
            dataset_name=args.dataset_name or split_root.name,
            operating_point=operating_point,
            max_images=args.max_images,
            warmup_images=args.warmup_images,
            gallery_size=args.gallery_size,
            device_probe=TorchDeviceProbe(device),
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    metrics = report["coco_mask_metrics"]
    runtime = report["runtime"]
    print(
        "[OK] Evaluation complete: "
        f"mask_mAP50={metrics['mask_mAP50']} "
        f"mask_mAP50_95={metrics['mask_mAP50_95']} "
        f"FPS={runtime['fps_batch1']:.2f}"
    )
    print(f"[OK] Report: {report['artifacts']['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
