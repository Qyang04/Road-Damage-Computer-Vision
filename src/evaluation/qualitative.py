"""Deterministic ground-truth versus prediction review galleries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2  # type: ignore[reportMissingImports]
import numpy as np
from pycocotools.coco import COCO  # type: ignore[reportMissingModuleSource]

from src.pipeline.schemas import DetectionResult

from .coco_metrics import CategoryContract
from .metrics import mask_iou


def select_review_manifest(
    coco: COCO,
    image_ids: Sequence[int],
    contract: CategoryContract,
    *,
    limit: int,
) -> dict[str, Any]:
    """Select class coverage, a clean-road negative, then fixed ID order."""

    if limit < 0:
        raise ValueError("gallery size cannot be negative")
    available = [int(image_id) for image_id in image_ids]
    available_set = set(available)
    categories_by_image: dict[int, set[int]] = {}
    for image_id in available:
        annotations = coco.loadAnns(coco.getAnnIds(imgIds=[image_id], iscrowd=None))
        categories_by_image[image_id] = {
            int(annotation["category_id"]) for annotation in annotations
        }

    selected: list[int] = []
    per_class: dict[str, list[int]] = {
        class_name: [] for class_name in contract.class_names
    }
    for class_name, category_id in zip(
        contract.class_names,
        contract.model_to_category,
    ):
        candidate = next(
            (
                image_id
                for image_id in available
                if image_id not in selected
                and category_id in categories_by_image[image_id]
            ),
            None,
        )
        if candidate is not None and len(selected) < limit:
            selected.append(candidate)
            per_class[class_name].append(candidate)

    negative_images = [
        image_id for image_id in available if not categories_by_image[image_id]
    ]
    selected_negatives: list[int] = []
    if negative_images and len(selected) < limit:
        selected_negatives.append(negative_images[0])
        selected.append(negative_images[0])

    for image_id in available:
        if len(selected) >= limit:
            break
        if image_id not in selected:
            selected.append(image_id)

    if not set(selected).issubset(available_set):
        raise RuntimeError("gallery manifest selected an image outside evaluation")
    return {
        "method": "class-coverage-then-negative-then-sorted-image-id",
        "per_class": per_class,
        "negative_images": selected_negatives,
        "image_ids": selected,
    }


def write_qualitative_gallery(
    records: Sequence[dict[str, Any]],
    *,
    selection: dict[str, Any],
    class_names: Sequence[str],
    output_dir: str | Path,
    iou_threshold: float,
) -> dict[str, Any]:
    """Render original, GT, and prediction panels for a frozen manifest."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_images: list[dict[str, Any]] = []
    for record in records:
        image_id = int(record["image_id"])
        frame = np.asarray(record["frame"])
        ground_truths = record["ground_truths"]
        predictions = record["predictions"]
        matched = _match_for_display(
            predictions,
            ground_truths,
            iou_threshold=iou_threshold,
        )
        original = _panel(frame, "ORIGINAL")
        gt_panel = _overlay_ground_truth(
            frame,
            ground_truths,
            class_names,
        )
        pred_panel = _overlay_predictions(
            frame,
            predictions,
            matched,
            class_names,
        )
        preview = _fit_preview(np.concatenate([original, gt_panel, pred_panel], axis=1))
        filename = f"{image_id:06d}_{Path(record['file_name']).stem}.jpg"
        preview_path = output_path / filename
        if not cv2.imwrite(str(preview_path), preview):
            raise RuntimeError(f"failed to write qualitative preview: {preview_path}")
        manifest_images.append(
            {
                "image_id": image_id,
                "file_name": str(record["file_name"]),
                "preview": filename,
                "ground_truth_instances": len(ground_truths),
                "predicted_instances": len(predictions),
                "matches": matched,
            }
        )

    manifest = {
        "image_ids": [int(record["image_id"]) for record in records],
        "selection": selection,
        "images": manifest_images,
    }
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _match_for_display(
    predictions: Sequence[DetectionResult],
    ground_truths: Sequence[dict[str, Any]],
    *,
    iou_threshold: float,
) -> list[dict[str, Any]]:
    matched_ground_truths: set[int] = set()
    matches: list[dict[str, Any]] = []
    prediction_order = sorted(
        range(len(predictions)),
        key=lambda index: -float(predictions[index].confidence),
    )
    for prediction_index in prediction_order:
        prediction = predictions[prediction_index]
        candidates = [
            index
            for index, ground_truth in enumerate(ground_truths)
            if index not in matched_ground_truths
            and int(ground_truth["class_id"]) == int(prediction.class_id)
        ]
        best_index: int | None = None
        best_iou = 0.0
        for ground_truth_index in candidates:
            observed_iou = mask_iou(
                prediction.mask,
                ground_truths[ground_truth_index]["mask"],
            )
            if observed_iou > best_iou:
                best_index = ground_truth_index
                best_iou = observed_iou
        status = "false_positive"
        if best_index is not None and best_iou >= iou_threshold:
            matched_ground_truths.add(best_index)
            status = "true_positive"
        matches.append(
            {
                "prediction_index": prediction_index,
                "ground_truth_index": best_index,
                "iou": float(best_iou),
                "status": status,
            }
        )
    return sorted(matches, key=lambda match: match["prediction_index"])


def _overlay_ground_truth(
    frame: np.ndarray,
    ground_truths: Sequence[dict[str, Any]],
    class_names: Sequence[str],
) -> np.ndarray:
    panel = frame.copy()
    for index, ground_truth in enumerate(ground_truths):
        class_id = int(ground_truth["class_id"])
        colour = _colour(class_id)
        panel = _blend_mask(panel, ground_truth["mask"], colour)
        _draw_mask_contour(panel, ground_truth["mask"], colour)
        _draw_label(
            panel,
            ground_truth["mask"],
            f"GT {index + 1}: {class_names[class_id]}",
            colour,
        )
    return _panel(panel, "GROUND TRUTH")


def _overlay_predictions(
    frame: np.ndarray,
    predictions: Sequence[DetectionResult],
    matches: Sequence[dict[str, Any]],
    class_names: Sequence[str],
) -> np.ndarray:
    panel = frame.copy()
    match_by_prediction = {
        int(match["prediction_index"]): match for match in matches
    }
    for index, prediction in enumerate(predictions):
        colour = _colour(int(prediction.class_id))
        panel = _blend_mask(panel, prediction.mask, colour)
        _draw_mask_contour(panel, prediction.mask, colour)
        match = match_by_prediction[index]
        label = (
            f"P {index + 1}: {class_names[prediction.class_id]} "
            f"{prediction.confidence:.2f} {match['status']} "
            f"IoU={match['iou']:.2f}"
        )
        _draw_label(panel, prediction.mask, label, colour)
    return _panel(panel, "PREDICTION")


def _blend_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    colour: tuple[int, int, int],
) -> np.ndarray:
    output = frame.copy()
    binary = np.asarray(mask) > 0
    if binary.any():
        overlay = np.zeros_like(output)
        overlay[binary] = colour
        output[binary] = cv2.addWeighted(
            output,
            0.55,
            overlay,
            0.45,
            0,
        )[binary]
    return output


def _draw_mask_contour(
    frame: np.ndarray,
    mask: np.ndarray,
    colour: tuple[int, int, int],
) -> None:
    contours, _ = cv2.findContours(
        (np.asarray(mask) > 0).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(frame, contours, -1, colour, 2)


def _draw_label(
    frame: np.ndarray,
    mask: np.ndarray,
    text: str,
    colour: tuple[int, int, int],
) -> None:
    ys, xs = np.where(np.asarray(mask) > 0)
    if not len(xs):
        return
    origin = (int(xs.min()), max(18, int(ys.min()) - 4))
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        colour,
        1,
        cv2.LINE_AA,
    )


def _panel(frame: np.ndarray, title: str) -> np.ndarray:
    title_height = 28
    panel = cv2.copyMakeBorder(
        frame,
        title_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    cv2.putText(
        panel,
        title,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def _fit_preview(preview: np.ndarray, max_width: int = 2400) -> np.ndarray:
    if preview.shape[1] <= max_width:
        return preview
    scale = max_width / preview.shape[1]
    size = (max_width, max(1, round(preview.shape[0] * scale)))
    return cv2.resize(preview, size, interpolation=cv2.INTER_AREA)


def _colour(class_id: int) -> tuple[int, int, int]:
    palette = (
        (0, 165, 255),
        (255, 120, 40),
        (80, 200, 80),
        (220, 80, 220),
        (40, 220, 220),
        (200, 120, 80),
        (80, 80, 240),
        (180, 180, 60),
        (240, 120, 160),
        (120, 200, 240),
    )
    return palette[class_id % len(palette)]
