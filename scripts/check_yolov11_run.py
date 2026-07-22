"""Validate YOLOv11 training artifacts after B4 finishes."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import yaml


DEFAULT_RUN_DIR = "runs/yolov11/road_damage_seg"
REQUIRED_FILES = (
    "args.yaml",
    "weights/best.pt",
    "weights/last.pt",
    "results.csv",
    "results.png",
    "MaskPR_curve.png",
)
METRIC_COLUMNS = (
    "epoch",
    "metrics/mAP50(M)",
    "metrics/mAP50-95(M)",
    "metrics/precision(M)",
    "metrics/recall(M)",
)
LOSS_COLUMNS = (
    "train/box_loss",
    "train/seg_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "val/box_loss",
    "val/seg_loss",
    "val/cls_loss",
    "val/dfl_loss",
)
RESULT_COLUMNS = METRIC_COLUMNS + LOSS_COLUMNS


def validate_yolov11_run(run_dir: str | Path) -> dict[str, float | int | str]:
    """Validate expected B4 outputs and return final mask metrics."""

    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing YOLO run directory: {root}")

    for relative_path in REQUIRED_FILES:
        artifact = root / relative_path
        if not artifact.is_file():
            raise FileNotFoundError(f"Missing YOLO artifact: {artifact}")
        if artifact.stat().st_size <= 0:
            raise ValueError(f"YOLO artifact is empty: {artifact}")

    rows = _read_results_csv(root / "results.csv")
    if not rows:
        raise ValueError(f"No metric rows found in {root / 'results.csv'}")

    configured_epochs = _read_configured_epochs(root / "args.yaml")
    _validate_finite_results(rows, root / "results.csv")
    final_row = rows[-1]
    best_row = max(rows, key=lambda row: float(row["metrics/mAP50-95(M)"]))
    return {
        "run_dir": str(root),
        "epoch": int(float(final_row["epoch"])),
        "best_epoch": int(float(best_row["epoch"])),
        "configured_epochs": configured_epochs,
        "mask_map50": float(best_row["metrics/mAP50(M)"]),
        "mask_map50_95": float(best_row["metrics/mAP50-95(M)"]),
        "mask_precision": float(best_row["metrics/precision(M)"]),
        "mask_recall": float(best_row["metrics/recall(M)"]),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = validate_yolov11_run(args.run_dir)
    print(f"[OK] YOLOv11 run artifacts exist: {summary['run_dir']}")
    print(
        "[best] "
        f"final_epoch={summary['epoch']} "
        f"configured_epochs={summary['configured_epochs']} "
        f"best_epoch={summary['best_epoch']} "
        f"mask_mAP50={summary['mask_map50']:.4f} "
        f"mask_mAP50-95={summary['mask_map50_95']:.4f} "
        f"precision={summary['mask_precision']:.4f} "
        f"recall={summary['mask_recall']:.4f}"
    )
    return 0


def _read_results_csv(results_csv: Path) -> list[dict[str, str]]:
    with results_csv.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{results_csv} is missing a header row")

        fieldnames = [field.strip() for field in reader.fieldnames]
        missing_columns = sorted(
            set(RESULT_COLUMNS).difference(set(fieldnames))
        )
        if missing_columns:
            raise ValueError(
                f"{results_csv} is missing required columns: {', '.join(missing_columns)}"
            )

        rows: list[dict[str, str]] = []
        for raw_row in reader:
            rows.append(
                {
                    key.strip(): (value or "").strip()
                    for key, value in raw_row.items()
                }
            )
    return rows


def _validate_finite_results(
    rows: list[dict[str, str]],
    results_csv: Path,
) -> None:
    for row in rows:
        epoch = row["epoch"]
        for column in RESULT_COLUMNS:
            raw_value = row[column]
            try:
                value = float(raw_value)
            except ValueError as exc:
                raise ValueError(
                    f"{results_csv} epoch {epoch} has invalid {column}={raw_value}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(
                    f"{results_csv} epoch {epoch} has non-finite "
                    f"{column}={raw_value}"
                )


def _read_configured_epochs(args_yaml: Path) -> int:
    run_args = yaml.safe_load(args_yaml.read_text(encoding="utf-8"))
    if not isinstance(run_args, dict) or "epochs" not in run_args:
        raise ValueError(f"{args_yaml} is missing a valid epochs setting")

    configured_epochs = int(run_args["epochs"])
    if configured_epochs <= 0:
        raise ValueError(f"{args_yaml} epochs must be positive")
    return configured_epochs


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
