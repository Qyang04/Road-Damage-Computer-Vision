"""Compute segmentation and runtime metrics."""

import numpy as np
from collections import defaultdict
from geopy.distance import geodesic

def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection over Union between two binary masks."""
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return intersection / union if union > 0 else 0.0

def match_detections(predictions: list, ground_truths: list,
                     iou_threshold: float = 0.50) -> dict:
    """
    Descending-confidence, one-to-one, same-class, mask IoU >= 0.50.
    Report Section III-C-2.

    predictions: [{image_id, class_id, confidence, mask}, ...]
    ground_truths: [{image_id, class_id, mask}, ...]
    """
    preds_sorted = sorted(predictions, key=lambda p: -p["confidence"])

    gt_by_image_class = defaultdict(list)
    for i, gt in enumerate(ground_truths):
        gt_by_image_class[(gt["image_id"], gt["class_id"])].append(i)

    matched_gt = set()
    tp, fp, matched_ious = [], [], []
    per_class_tp = defaultdict(int)
    per_class_fp = defaultdict(int)
    per_class_fn = defaultdict(int)

    for pred in preds_sorted:
        key = (pred["image_id"], pred["class_id"])
        candidates = [i for i in gt_by_image_class.get(key, [])
                      if i not in matched_gt]

        best_iou, best_idx = 0.0, None
        for gt_idx in candidates:
            iou = mask_iou(pred["mask"], ground_truths[gt_idx]["mask"])
            if iou > best_iou:
                best_iou, best_idx = iou, gt_idx

        if best_idx is not None and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            tp.append(pred)
            matched_ious.append(best_iou)
            per_class_tp[pred["class_id"]] += 1
        else:
            fp.append(pred)
            per_class_fp[pred["class_id"]] += 1

    fn = [gt for i, gt in enumerate(ground_truths) if i not in matched_gt]
    for gt in fn:
        per_class_fn[gt["class_id"]] += 1

    precision = len(tp) / (len(tp) + len(fp)) if (tp or fp) else 0.0
    recall = len(tp) / (len(tp) + len(fn)) if (tp or fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "tp": len(tp), "fp": len(fp), "fn": len(fn),
        "precision": precision, "recall": recall,
        "f1": f1, "mean_iou": mean_iou,
        "per_class_tp": dict(per_class_tp),
        "per_class_fp": dict(per_class_fp),
        "per_class_fn": dict(per_class_fn),
    }

def compute_geospatial_accuracy(interpolated_points: list,
                                reference_points: list) -> dict:
    """
    Both args: list of (lat, lon) tuples, same length and order.
    Report Section III-C-2 / III-E-1.
    """
    assert len(interpolated_points) == len(reference_points)
    errors_m = np.array([
        geodesic(i, r).meters
        for i, r in zip(interpolated_points, reference_points)
    ])
    return {
        "mean_error_m": float(np.mean(errors_m)),
        "median_error_m": float(np.median(errors_m)),
        "p95_error_m": float(np.percentile(errors_m, 95)),
        "n_points": len(errors_m),
    }