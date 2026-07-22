"""Run Mask R-CNN evaluation on the COCO test split and export reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from src.evaluation.metrics import (
    confusion_matrix_from_detections,
    match_detections,
)
from src.models.maskrcnn.predictor import MaskRCNNPredictor


DEFAULT_REPORT_BASENAME = "maskrcnn_confusion_matrix"
DEFAULT_WEIGHTS = "runs/maskrcnn/phase2/model_final.pth"


def evaluate_maskrcnn(
    weights_path: str | Path,
    config: dict[str, Any],
    *,
    test_root: str | Path | None = None,
    output_dir: str | Path = "outputs/reports",
    max_images: int | None = None,
    score_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate Mask R-CNN on the test split and write report files."""

    test_root_path = Path(test_root or Path(config["paths"]["data_splits"]) / "test")
    ann_path = test_root_path / "annotations.json"
    image_dir = test_root_path / "images"

    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing test annotations: {ann_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing test image directory: {image_dir}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    coco = COCO(str(ann_path))
    image_ids = sorted(coco.getImgIds())
    if max_images is not None:
        image_ids = image_ids[:max_images]

    predictor = MaskRCNNPredictor(weights_path, config, score_threshold=score_threshold)
    predictions, ground_truths = _collect_detections(coco, image_ids, image_dir, predictor)

    class_names = _class_names(config)
    iou_threshold = float(config["evaluation"]["mask_iou_match_threshold"])

    detection_metrics = match_detections(
        predictions,
        ground_truths,
        iou_threshold=iou_threshold,
    )
    confusion = confusion_matrix_from_detections(
        predictions,
        ground_truths,
        num_classes=len(class_names),
        iou_threshold=iou_threshold,
    )

    report = {
        "weights_path": str(weights_path),
        "test_root": str(test_root_path),
        "annotations": str(ann_path),
        "images_evaluated": len(image_ids),
        "prediction_count": len(predictions),
        "ground_truth_count": len(ground_truths),
        "iou_threshold": iou_threshold,
        "score_threshold": predictor.score_threshold,
        "class_names": class_names + ["background"],
        "detection_metrics": detection_metrics,
        "confusion_matrix": confusion["matrix"].tolist(),
        "confusion_summary": {
            "background_index": confusion["background_index"],
            "tp": confusion["tp"],
            "fp": confusion["fp"],
            "fn": confusion["fn"],
            "off_diagonal": confusion["off_diagonal"],
            "precision": confusion["precision"],
            "recall": confusion["recall"],
            "f1": confusion["f1"],
            "mean_iou": confusion["mean_iou"],
            "per_class_support": dict(zip(class_names, confusion["per_class_support"])),
            "per_class_predicted": dict(zip(class_names, confusion["per_class_predicted"])),
            "per_class_tp": dict(zip(class_names, confusion["per_class_tp"])),
            "top_confusions": _top_confusions(confusion["matrix"], class_names),
        },
    }

    report_base = output_path / DEFAULT_REPORT_BASENAME
    _write_json(report_base.with_suffix(".json"), report)
    _write_csv(report_base.with_suffix(".csv"), confusion["matrix"], class_names + ["background"])
    return report


def _collect_detections(
    coco: COCO,
    image_ids: list[int],
    image_dir: Path,
    predictor: MaskRCNNPredictor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions: list[dict[str, Any]] = []
    ground_truths: list[dict[str, Any]] = []

    for img_info in coco.loadImgs(image_ids):
        image_path = image_dir / img_info["file_name"]
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Failed to read test image: {image_path}")

        for det in predictor.predict_frame(frame):
            predictions.append({
                "image_id": int(img_info["id"]),
                "class_id": int(det.class_id),
                "confidence": float(det.confidence),
                "mask": det.mask.astype(np.uint8),
            })

        ann_ids = coco.getAnnIds(imgIds=[img_info["id"]], iscrowd=None)
        for ann in coco.loadAnns(ann_ids):
            ground_truths.append({
                "image_id": int(img_info["id"]),
                "class_id": int(ann["category_id"]),
                "mask": _decode_coco_mask(ann, img_info["height"], img_info["width"]),
            })

    return predictions, ground_truths


def _decode_coco_mask(annotation: dict[str, Any], height: int, width: int) -> np.ndarray:
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        rle = mask_utils.frPyObjects(segmentation, height, width)
    else:
        rle = segmentation

    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = np.any(mask, axis=2)
    return mask.astype(np.uint8)


def _class_names(config: dict[str, Any]) -> list[str]:
    return [name for _, name in sorted(config["classes"].items(), key=lambda item: int(item[0]))]


def _top_confusions(matrix: np.ndarray, class_names: list[str], limit: int = 10) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    num_classes = len(class_names)
    for gt_idx in range(num_classes):
        for pred_idx in range(num_classes):
            if gt_idx == pred_idx:
                continue
            count = int(matrix[gt_idx, pred_idx])
            if count <= 0:
                continue
            entries.append({
                "ground_truth": class_names[gt_idx],
                "predicted": class_names[pred_idx],
                "count": count,
            })

    entries.sort(key=lambda entry: (-entry["count"], entry["ground_truth"], entry["predicted"]))
    return entries[:limit]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as report_file:
        json.dump(payload, report_file, indent=2)


def _write_csv(path: Path, matrix: np.ndarray, labels: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["ground_truth"] + labels)
        for label, row in zip(labels, matrix.tolist()):
            writer.writerow([label] + row)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--test-root", default=None)
    parser.add_argument("--output-dir", default="outputs/reports")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    return parser.parse_args(argv)


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = evaluate_maskrcnn(
        args.weights,
        _load_config(args.config),
        test_root=args.test_root,
        output_dir=args.output_dir,
        max_images=args.max_images,
        score_threshold=args.score_threshold,
    )

    summary = report["confusion_summary"]
    print(f"Evaluated {report['images_evaluated']} images")
    print(
        "Precision={:.4f} Recall={:.4f} F1={:.4f} MeanIoU={:.4f}".format(
            summary["precision"],
            summary["recall"],
            summary["f1"],
            summary["mean_iou"],
        )
    )
    print(f"TP={summary['tp']} FP={summary['fp']} FN={summary['fn']} OffDiagonal={summary['off_diagonal']}")
    if summary["top_confusions"]:
        print("Top class confusions:")
        for entry in summary["top_confusions"]:
            print(
                f"  {entry['ground_truth']} -> {entry['predicted']}: {entry['count']}"
            )
    print(f"Wrote reports to {Path(args.output_dir) / DEFAULT_REPORT_BASENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())