"""Shared MMDetection config helpers for Track C.

The trainer and the predictor have to agree on three things or the weights
mean something different at inference time than they did at training time:
the base config they start from, the class list order, and the locked
thresholds/input size out of ``config.yaml``. Keeping that agreement in one
module is what stops the two files drifting apart.

Heavy ``mmengine`` imports stay lazy (inside functions) so the plumbing can be
unit-tested on a laptop without mmdet/mmcv/torch installed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


# MMDetection model-zoo base config for Mask R-CNN R50-FPN (the backbone locked
# in config.yaml: maskrcnn.backbone: resnet50).
BASE_CONFIG = "mmdet::mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py"


def class_names(config: dict[str, Any]) -> list[str]:
    """Return the 10 damage classes in locked D00..D50 id order.

    ``config.yaml`` stores classes as a mapping keyed by class id; the list
    index must equal the class id, because that is how both predictors turn a
    model label back into a class name for ``DetectionResult``.
    """

    classes = config["classes"]
    return [classes[key] for key in sorted(classes, key=int)]


def apply_model_overrides(cfg: Any, config: dict[str, Any]) -> None:
    """Retarget the 80-class COCO base config onto the locked road-damage setup.

    Applied identically at train and inference time: 10 classes on both heads,
    plus the disclosed operating point (score_thr 0.05, NMS IoU 0.5) that the
    report requires Mask R-CNN to be measured at.
    """

    mrcnn = config["maskrcnn"]
    num_classes = len(config["classes"])

    cfg.model.roi_head.bbox_head.num_classes = num_classes
    cfg.model.roi_head.mask_head.num_classes = num_classes
    cfg.model.test_cfg.rcnn.score_thr = mrcnn["score_threshold"]
    cfg.model.test_cfg.rcnn.nms.iou_threshold = mrcnn["nms_threshold"]


def set_image_scale(pipeline: list[dict[str, Any]], img_size: int) -> None:
    """Point every Resize transform in a pipeline at the locked square input."""

    for transform in pipeline:
        if transform.get("type") == "Resize":
            transform["scale"] = (img_size, img_size)
            transform["keep_ratio"] = True


def load_base_config(loader: Callable[[], Any] | None = None) -> Any:
    """Load the Mask R-CNN R50-FPN base config (or whatever a test injects)."""

    load = loader or _default_base_config_loader()
    return load()


def _default_base_config_loader() -> Callable[[], Any]:
    from mmengine.hub import get_config

    return lambda: get_config(BASE_CONFIG)
