"""COCO mask encoding, taxonomy validation, and AP reporting."""

from __future__ import annotations

import copy
import io
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from pycocotools import mask as mask_utils  # type: ignore[reportMissingModuleSource]
from pycocotools.coco import COCO  # type: ignore[reportMissingModuleSource]
from pycocotools.cocoeval import COCOeval  # type: ignore[reportMissingModuleSource]

from src.pipeline.schemas import DetectionResult


@dataclass(frozen=True)
class CategoryContract:
    """Mapping between contiguous model labels and COCO category IDs."""

    class_names: tuple[str, ...]
    model_to_category: tuple[int, ...]
    category_to_model: dict[int, int]

    @property
    def category_ids_by_class(self) -> dict[str, int]:
        return dict(zip(self.class_names, self.model_to_category))


def build_category_contract(
    coco: COCO,
    class_names: Sequence[str],
) -> CategoryContract:
    """Require the dataset taxonomy to match the configured model taxonomy."""

    configured = tuple(str(name) for name in class_names)
    if not configured or len(set(configured)) != len(configured):
        raise ValueError("configured class contract must contain unique class names")

    categories = coco.loadCats(coco.getCatIds())
    by_name = {str(category["name"]): int(category["id"]) for category in categories}
    if len(by_name) != len(categories):
        raise ValueError("dataset class contract contains duplicate category names")
    if set(by_name) != set(configured):
        missing = sorted(set(configured) - set(by_name))
        unexpected = sorted(set(by_name) - set(configured))
        raise ValueError(
            "dataset class contract does not match config; "
            f"missing={missing}, unexpected={unexpected}"
        )

    model_to_category = tuple(by_name[name] for name in configured)
    return CategoryContract(
        class_names=configured,
        model_to_category=model_to_category,
        category_to_model={
            category_id: model_id
            for model_id, category_id in enumerate(model_to_category)
        },
    )


def ground_truths_for_image(
    coco: COCO,
    image_id: int,
    contract: CategoryContract,
) -> list[dict[str, Any]]:
    """Decode all non-crowd ground-truth instances for one image."""

    ground_truths: list[dict[str, Any]] = []
    annotation_ids = coco.getAnnIds(imgIds=[image_id], iscrowd=None)
    for annotation in coco.loadAnns(annotation_ids):
        category_id = int(annotation["category_id"])
        if category_id not in contract.category_to_model:
            raise ValueError(
                f"annotation category {category_id} is outside the class contract"
            )
        mask = np.asarray(coco.annToMask(annotation), dtype=np.uint8)
        if mask.ndim != 2 or not mask.any():
            raise ValueError(
                f"annotation {annotation.get('id')} has an empty or invalid mask"
            )
        ground_truths.append(
            {
                "image_id": int(image_id),
                "class_id": contract.category_to_model[category_id],
                "mask": mask,
                "annotation_id": int(annotation["id"]),
            }
        )
    return ground_truths


def encode_prediction(
    detection: DetectionResult,
    *,
    image_id: int,
    image_shape: tuple[int, int],
    contract: CategoryContract,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a shared detection and encode it for matching and COCOeval."""

    class_id = int(detection.class_id)
    if not 0 <= class_id < len(contract.class_names):
        raise ValueError(
            f"prediction class ID {class_id} is outside the class contract"
        )
    mask = np.asarray(detection.mask)
    if mask.shape != image_shape:
        raise ValueError(
            "prediction mask must match the original image shape; "
            f"expected {image_shape}, observed {mask.shape}"
        )
    mask = (mask > 0).astype(np.uint8)
    if not mask.any():
        raise ValueError("scored prediction contains an empty mask")
    confidence = float(detection.confidence)
    if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"prediction confidence must be in [0, 1], got {confidence}")

    matching_record = {
        "image_id": int(image_id),
        "class_id": class_id,
        "confidence": confidence,
        "mask": mask,
    }
    rle = mask_utils.encode(np.asfortranarray(mask))
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("ascii")
    x1, y1, x2, y2 = (float(value) for value in detection.bbox)
    coco_record = {
        "image_id": int(image_id),
        "category_id": contract.model_to_category[class_id],
        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
        "score": confidence,
        "segmentation": rle,
    }
    return matching_record, coco_record


def evaluate_coco_masks(
    coco_gt: COCO,
    predictions: list[dict[str, Any]],
    *,
    image_ids: Sequence[int],
    contract: CategoryContract,
) -> dict[str, Any]:
    """Compute aggregate and per-class COCO mask AP on fixed image IDs."""

    prediction_payload: Any = copy.deepcopy(predictions)
    coco_dt = (
        coco_gt.loadRes(prediction_payload)
        if predictions
        else _empty_results(coco_gt)
    )
    evaluator = COCOeval(coco_gt, coco_dt, iouType="segm")
    evaluator.params.imgIds = [int(image_id) for image_id in image_ids]
    evaluator.params.catIds = list(contract.model_to_category)
    summary_buffer = io.StringIO()
    with redirect_stdout(summary_buffer):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    precision = evaluator.eval["precision"]
    per_class: dict[str, dict[str, float | None]] = {}
    iou_50_indices = np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))
    if len(iou_50_indices) != 1:
        raise RuntimeError("COCO evaluator does not expose exactly one IoU=0.50 row")
    iou_50_index = int(iou_50_indices[0])
    for class_index, class_name in enumerate(contract.class_names):
        per_class[class_name] = {
            "mask_AP50_95": _valid_mean(precision[:, :, class_index, 0, -1]),
            "mask_AP50": _valid_mean(
                precision[iou_50_index, :, class_index, 0, -1]
            ),
        }

    stats = evaluator.stats
    return {
        "mask_mAP50_95": _finite_metric(stats[0]),
        "mask_mAP50": _finite_metric(stats[1]),
        "mask_AP_small": _finite_metric(stats[3]),
        "mask_AP_medium": _finite_metric(stats[4]),
        "mask_AP_large": _finite_metric(stats[5]),
        "per_class": per_class,
        "coco_summary": summary_buffer.getvalue().strip(),
    }


def _valid_mean(values: np.ndarray) -> float | None:
    valid = np.asarray(values, dtype=float)
    valid = valid[valid > -1]
    return float(valid.mean()) if valid.size else None


def _finite_metric(value: Any) -> float | None:
    numeric = float(value)
    return numeric if np.isfinite(numeric) and numeric >= 0 else None


def _empty_results(coco_gt: COCO) -> COCO:
    coco_dt = COCO()
    coco_dt.dataset = {
        "images": copy.deepcopy(coco_gt.dataset.get("images", [])),
        "categories": copy.deepcopy(coco_gt.dataset.get("categories", [])),
        "annotations": [],
    }
    coco_dt.createIndex()
    return coco_dt
