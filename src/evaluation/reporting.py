"""Consolidate comparable instance-segmentation evaluation reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .comparator import select_model


def consolidate_evaluation_reports(
    report_paths: Sequence[str | Path],
    *,
    output_dir: str | Path,
    yolo_model_name: str = "yolov11-seg",
    maskrcnn_model_name: str = "maskrcnn",
    delta_ap50_threshold: float = 0.05,
    min_yolo_fps: float = 30.0,
) -> dict[str, Any]:
    """Write a comparable table without promoting the hybrid silently."""

    if len(report_paths) < 2:
        raise ValueError("at least two evaluation reports are required")
    reports = [_read_report(path) for path in report_paths]
    _validate_same_dataset(reports)

    rows = [_report_row(report) for report in reports]
    by_model = {row["model"]: row for row in rows}
    if len(by_model) != len(rows):
        raise ValueError("evaluation reports must use unique model names")

    selection: dict[str, Any] | None = None
    if yolo_model_name in by_model and maskrcnn_model_name in by_model:
        yolo_row = by_model[yolo_model_name]
        maskrcnn_row = by_model[maskrcnn_model_name]
        winner = select_model(
            {
                "mAP_50": yolo_row["mask_mAP50"],
                "fps": yolo_row["fps_batch1"],
            },
            {
                "mAP_50": maskrcnn_row["mask_mAP50"],
                "fps": maskrcnn_row["fps_batch1"],
            },
            delta_ap50_threshold=delta_ap50_threshold,
            min_fps=min_yolo_fps,
        )
        selection = {
            "policy": "locked-yolo-vs-maskrcnn",
            "winner": winner,
            "hybrid_status": "research-only",
        }

    dataset = reports[0]["dataset"]
    per_class = {
        report["model"]["name"]: report["coco_mask_metrics"]["per_class"]
        for report in reports
    }
    result = {
        "schema_version": 1,
        "dataset": {
            "annotation_sha256": dataset["annotation_sha256"],
            "classes": dataset["classes"],
            "images_evaluated": dataset["images_evaluated"],
        },
        "rows": rows,
        "per_class": per_class,
        "selection": selection,
    }
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_path / "comparison.csv", rows)
    _write_per_class_csv(
        output_path / "per_class_ap.csv",
        per_class,
        dataset["classes"],
    )
    return result


def _read_report(path: str | Path) -> dict[str, Any]:
    report_path = Path(path)
    if not report_path.is_file():
        raise FileNotFoundError(f"evaluation report not found: {report_path}")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"unsupported evaluation report: {report_path}")
    return payload


def _validate_same_dataset(reports: Sequence[Mapping[str, Any]]) -> None:
    first = reports[0]["dataset"]
    expected = (
        first["annotation_sha256"],
        tuple(first["classes"]),
        int(first["images_evaluated"]),
    )
    for report in reports[1:]:
        dataset = report["dataset"]
        observed = (
            dataset["annotation_sha256"],
            tuple(dataset["classes"]),
            int(dataset["images_evaluated"]),
        )
        if observed != expected:
            raise ValueError(
                "all reports must evaluate the same dataset, classes, and image count"
            )


def _report_row(report: Mapping[str, Any]) -> dict[str, Any]:
    model = report["model"]
    coco = report["coco_mask_metrics"]
    operating = report["operating_point_metrics"]
    runtime = report["runtime"]
    return {
        "model": model["name"],
        "mask_mAP50": coco["mask_mAP50"],
        "mask_mAP50_95": coco["mask_mAP50_95"],
        "precision": operating["precision"],
        "recall": operating["recall"],
        "f1": operating["f1"],
        "mean_iou": operating["mean_iou"],
        "fps_batch1": runtime["fps_batch1"],
        "median_latency_ms": runtime["median_latency_ms"],
        "p95_latency_ms": runtime["p95_latency_ms"],
        "peak_vram_mib": runtime["peak_vram_mib"],
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_per_class_csv(
    path: Path,
    per_class: Mapping[str, Mapping[str, Mapping[str, Any]]],
    class_names: Sequence[str],
) -> None:
    fields = ["model", "class_name", "mask_AP50", "mask_AP50_95"]
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for model_name, metrics_by_class in per_class.items():
            if set(metrics_by_class) != set(class_names):
                raise ValueError(
                    f"per-class AP for {model_name} does not match dataset classes"
                )
            for class_name in class_names:
                metrics = metrics_by_class[class_name]
                writer.writerow(
                    {
                        "model": model_name,
                        "class_name": class_name,
                        "mask_AP50": metrics["mask_AP50"],
                        "mask_AP50_95": metrics["mask_AP50_95"],
                    }
                )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--yolo-model-name", default="yolov11-seg")
    parser.add_argument("--maskrcnn-model-name", default="maskrcnn")
    parser.add_argument("--delta-ap50-threshold", type=float, default=0.05)
    parser.add_argument("--min-yolo-fps", type=float, default=30.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = consolidate_evaluation_reports(
            args.reports,
            output_dir=args.output_dir,
            yolo_model_name=args.yolo_model_name,
            maskrcnn_model_name=args.maskrcnn_model_name,
            delta_ap50_threshold=args.delta_ap50_threshold,
            min_yolo_fps=args.min_yolo_fps,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"[OK] Consolidated {len(result['rows'])} evaluation report(s)")
    print(f"[OK] Output: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
