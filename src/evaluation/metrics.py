"""Compute segmentation and runtime metrics."""

from collections import defaultdict

import numpy as np

# === Track A: traditional CV baseline evaluation ===


def evaluate_baseline(test_split_dir: str, gt_json: str, config: dict) -> dict:
    """
    Runs the Track A traditional CV baseline over a COCO test split and
    reports bbox mAP via pycocotools. The dataset's Crack class was dropped
    (see src/data/kaggle_prepare.py), so only "pothole" detections are
    scored against the ground truth's Pothole class (id 0); "crack"
    detections from the CV heuristic are discarded since there is no
    ground-truth class left for them to match.
    """
    import cv2
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from src.models.baseline.traditional_cv import detect

    coco_gt = COCO(gt_json)
    coco_dt_list = []
    for img_info in coco_gt.loadImgs(coco_gt.getImgIds()):
        frame = cv2.imread(f"{test_split_dir}/images/{img_info['file_name']}")
        if frame is None:
            continue
        for det in detect(frame, config):
            if det.class_name != "pothole":
                continue
            coco_dt_list.append({
                "image_id": img_info["id"],
                "category_id": 0,
                "bbox": list(det.bbox),
                "score": 1.0,
            })
    if not coco_dt_list:
        return {"note": "no detections - baseline likely too conservative on this test set"}
    coco_dt = coco_gt.loadRes(coco_dt_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return {"mAP_50": coco_eval.stats[1], "mAP_50_95": coco_eval.stats[0]}


# === Track D: model evaluation ===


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



def confusion_matrix_from_detections(
    predictions: list,
    ground_truths: list,
    num_classes: int,
    iou_threshold: float = 0.50,
    background_label: str = "background",
) -> dict:
    """Build an object-detection confusion matrix from segmentation masks.

    Rows are ground-truth classes, columns are predicted classes. The final row
    and final column represent background.

    Matching is per image, descending-confidence, one-to-one, and class-agnostic
    once the image is fixed. This lets off-diagonal cells capture real class
    confusions instead of collapsing them into separate FP/FN counts.
    """

    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes!r}")

    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    bg_index = num_classes

    preds_by_image = defaultdict(list)
    gts_by_image = defaultdict(list)

    for pred in predictions:
        preds_by_image[pred["image_id"]].append(pred)
    for gt in ground_truths:
        gts_by_image[gt["image_id"]].append(gt)

    image_ids = sorted(set(preds_by_image) | set(gts_by_image))
    matched_ious: list[float] = []

    for image_id in image_ids:
        image_preds = sorted(
            preds_by_image.get(image_id, []),
            key=lambda pred: -pred["confidence"],
        )
        image_gts = gts_by_image.get(image_id, [])
        matched_gt = set()

        for pred in image_preds:
            best_iou, best_idx = 0.0, None
            for gt_idx, gt in enumerate(image_gts):
                if gt_idx in matched_gt:
                    continue
                iou = mask_iou(pred["mask"], gt["mask"])
                if iou > best_iou:
                    best_iou, best_idx = iou, gt_idx

            pred_class = int(pred["class_id"])
            if best_idx is not None and best_iou >= iou_threshold:
                gt = image_gts[best_idx]
                gt_class = int(gt["class_id"])
                matrix[gt_class, pred_class] += 1
                matched_gt.add(best_idx)
                matched_ious.append(best_iou)
            else:
                matrix[bg_index, pred_class] += 1

        for gt_idx, gt in enumerate(image_gts):
            if gt_idx in matched_gt:
                continue
            gt_class = int(gt["class_id"])
            matrix[gt_class, bg_index] += 1

    tp = int(np.trace(matrix[:num_classes, :num_classes]))
    fp = int(matrix[bg_index, :num_classes].sum())
    fn = int(matrix[:num_classes, bg_index].sum())
    total_matches = int(matrix[:num_classes, :num_classes].sum())
    off_diagonal = total_matches - tp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    per_class_support = matrix[:num_classes, :].sum(axis=1).astype(int).tolist()
    per_class_predicted = matrix[:, :num_classes].sum(axis=0).astype(int).tolist()
    per_class_tp = np.diag(matrix[:num_classes, :num_classes]).astype(int).tolist()

    return {
        "matrix": matrix,
        "labels": [str(class_id) for class_id in range(num_classes)] + [background_label],
        "background_index": bg_index,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "off_diagonal": int(off_diagonal),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "per_class_support": per_class_support,
        "per_class_predicted": per_class_predicted,
        "per_class_tp": per_class_tp,
    }



def compute_geospatial_accuracy(interpolated_points: list,
                                reference_points: list) -> dict:
    """
    Both args: list of (lat, lon) tuples, same length and order.
    Report Section III-C-2 / III-E-1.
    """
    from geopy.distance import geodesic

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
