"""Tests for the detection matching protocol and model selection."""

import numpy as np
from src.evaluation.metrics import (
    confusion_matrix_from_detections,
    mask_iou,
    match_detections,
)
from src.evaluation.comparator import select_model


def make_mask(h=640, w=640, fill=False):
    """Create a blank or filled binary mask."""
    m = np.zeros((h, w), dtype=np.uint8)
    if fill:
        m[100:200, 100:200] = 1  # 100x100 filled square
    return m


def make_pred(image_id, class_id, confidence, mask):
    return {
        "image_id": image_id,
        "class_id": class_id,
        "confidence": confidence,
        "mask": mask,
    }


def make_gt(image_id, class_id, mask):
    return {
        "image_id": image_id,
        "class_id": class_id,
        "mask": mask,
    }


def test_iou_perfect_overlap():
    m = make_mask(fill=True)
    assert mask_iou(m, m) == 1.0


def test_iou_no_overlap():
    m1 = np.zeros((640, 640), dtype=np.uint8)
    m2 = np.zeros((640, 640), dtype=np.uint8)
    m1[0:10, 0:10] = 1
    m2[500:510, 500:510] = 1
    assert mask_iou(m1, m2) == 0.0


def test_iou_empty_masks():
    m = np.zeros((640, 640), dtype=np.uint8)
    assert mask_iou(m, m) == 0.0


def test_perfect_match_is_tp():
    mask = make_mask(fill=True)
    preds = [make_pred(0, 6, 0.9, mask)]
    gts = [make_gt(0, 6, mask)]
    result = match_detections(preds, gts, iou_threshold=0.5)
    assert result["tp"] == 1
    assert result["fp"] == 0
    assert result["fn"] == 0


def test_wrong_class_is_fp_and_fn():
    mask = make_mask(fill=True)
    preds = [make_pred(0, 6, 0.9, mask)]   # predicts D40
    gts = [make_gt(0, 0, mask)]             # ground truth is D00
    result = match_detections(preds, gts, iou_threshold=0.5)
    assert result["tp"] == 0
    assert result["fp"] == 1
    assert result["fn"] == 1


def test_no_overlap_is_fp_and_fn():
    m1 = np.zeros((640, 640), dtype=np.uint8)
    m2 = np.zeros((640, 640), dtype=np.uint8)
    m1[0:10, 0:10] = 1
    m2[500:510, 500:510] = 1
    preds = [make_pred(0, 6, 0.9, m1)]
    gts = [make_gt(0, 6, m2)]
    result = match_detections(preds, gts, iou_threshold=0.5)
    assert result["tp"] == 0
    assert result["fp"] == 1
    assert result["fn"] == 1


def test_duplicate_prediction_only_one_tp():
    mask = make_mask(fill=True)
    preds = [
        make_pred(0, 6, 0.9, mask),
        make_pred(0, 6, 0.8, mask),  # duplicate
    ]
    gts = [make_gt(0, 6, mask)]
    result = match_detections(preds, gts, iou_threshold=0.5)
    assert result["tp"] == 1
    assert result["fp"] == 1


def test_no_predictions_all_fn():
    mask = make_mask(fill=True)
    result = match_detections([], [make_gt(0, 6, mask)], iou_threshold=0.5)
    assert result["tp"] == 0
    assert result["fn"] == 1


def test_confusion_matrix_tracks_wrong_class_off_diagonal():
    mask = make_mask(fill=True)
    result = confusion_matrix_from_detections(
        [make_pred(0, 6, 0.9, mask)],
        [make_gt(0, 0, mask)],
        num_classes=10,
        iou_threshold=0.5,
    )

    matrix = result["matrix"]
    assert matrix[0, 6] == 1
    assert result["tp"] == 0
    assert result["off_diagonal"] == 1
    assert result["fp"] == 0
    assert result["fn"] == 0


def test_confusion_matrix_uses_background_for_fp_and_fn():
    pred_mask = np.zeros((640, 640), dtype=np.uint8)
    gt_mask = np.zeros((640, 640), dtype=np.uint8)
    pred_mask[0:10, 0:10] = 1
    gt_mask[500:510, 500:510] = 1

    result = confusion_matrix_from_detections(
        [make_pred(0, 6, 0.9, pred_mask)],
        [make_gt(0, 0, gt_mask)],
        num_classes=10,
        iou_threshold=0.5,
    )

    matrix = result["matrix"]
    bg = result["background_index"]
    assert matrix[bg, 6] == 1
    assert matrix[0, bg] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1


def test_confusion_matrix_matches_highest_confidence_first():
    mask = make_mask(fill=True)
    result = confusion_matrix_from_detections(
        [
            make_pred(0, 6, 0.95, mask),
            make_pred(0, 0, 0.85, mask),
        ],
        [make_gt(0, 0, mask)],
        num_classes=10,
        iou_threshold=0.5,
    )

    matrix = result["matrix"]
    bg = result["background_index"]
    assert matrix[0, 6] == 1
    assert matrix[bg, 0] == 1


def test_yolo_selected_when_close_and_fast():
    yolo = {"mAP_50": 0.72, "fps": 45}
    maskrcnn = {"mAP_50": 0.75, "fps": 12}
    winner = select_model(yolo, maskrcnn)
    assert winner == "YOLOv11-seg"


def test_maskrcnn_selected_when_gap_too_large():
    yolo = {"mAP_50": 0.60, "fps": 45}
    maskrcnn = {"mAP_50": 0.75, "fps": 12}
    winner = select_model(yolo, maskrcnn)
    assert winner == "Mask R-CNN"


def test_maskrcnn_selected_when_yolo_too_slow():
    yolo = {"mAP_50": 0.72, "fps": 20}  # below 30 FPS
    maskrcnn = {"mAP_50": 0.75, "fps": 12}
    winner = select_model(yolo, maskrcnn)
    assert winner == "Mask R-CNN"