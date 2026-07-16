"""Build training augmentation pipelines.

Track A4. Values mirror config.yaml -> augmentation. Mosaic is handled
natively by the Ultralytics YOLOv11 trainer (Track B); implement it manually
only if Mask R-CNN's DatasetMapper (Track C) needs it.
"""

from __future__ import annotations

import inspect

import albumentations as A


def _random_resized_crop(input_size: int) -> A.RandomResizedCrop:
    # Albumentations 2.x replaced height=/width= with size=(h, w).
    params = inspect.signature(A.RandomResizedCrop.__init__).parameters
    if "size" in params:
        return A.RandomResizedCrop(
            size=(input_size, input_size), scale=(0.5, 1.0), p=0.3
        )
    return A.RandomResizedCrop(
        height=input_size, width=input_size, scale=(0.5, 1.0), p=0.3
    )


def get_train_transform(input_size: int = 640) -> A.Compose:
    """Training-time augmentation with COCO bbox passthrough."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.3, contrast_limit=0.3, p=0.5
            ),
            _random_resized_crop(input_size),
        ],
        bbox_params=A.BboxParams(format="coco", label_fields=["category_ids"]),
    )
