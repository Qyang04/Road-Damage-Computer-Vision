"""Compare candidate road damage models."""

def select_model(yolo_metrics: dict, maskrcnn_metrics: dict,
                 delta_ap50_threshold: float = 0.05,
                 min_fps: float = 30) -> str:
    """
    ΔAP50 = MaskRCNN mAP@0.5 − YOLO mAP@0.5
    YOLO selected iff ΔAP50 <= 0.05 AND YOLO FPS >= 30.
    Otherwise Mask R-CNN. Report Section III-G-3.
    """
    delta_ap50 = maskrcnn_metrics["mAP_50"] - yolo_metrics["mAP_50"]
    yolo_fps = yolo_metrics["fps"]

    if delta_ap50 <= delta_ap50_threshold and yolo_fps >= min_fps:
        winner = "YOLOv11-seg"
        reason = (f"ΔAP50={delta_ap50:.3f} ≤ 0.05 "
                  f"and YOLO FPS={yolo_fps:.1f} ≥ 30")
    else:
        winner = "Mask R-CNN"
        reason = (f"ΔAP50={delta_ap50:.3f} exceeds 0.05 "
                  f"or YOLO FPS={yolo_fps:.1f} < 30")

    print(f"\n[MODEL SELECTION] Winner: {winner}\n  Reason: {reason}")
    return winner