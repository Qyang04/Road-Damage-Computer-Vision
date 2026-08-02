"""Empirically calibrate severity.compute_severity's scaling factor and
LOW/MEDIUM/HIGH thresholds against a real directory of road images"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pillow_heif
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.dependencies import find_weights_path, load_config  # noqa: E402
from src.models.yolov11.predictor import YOLOv11Predictor  # noqa: E402

pillow_heif.register_heif_opener()

HEIF_EXTENSIONS = {".heic", ".heif"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"} | HEIF_EXTENSIONS


def read_image_bgr(path: Path) -> np.ndarray | None:
    if path.suffix.lower() in HEIF_EXTENSIONS:
        try:
            with Image.open(path) as img:
                rgb = np.array(img.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return cv2.imread(str(path))

CURRENT_SCALE = 5.0
CURRENT_LOW = 0.33
CURRENT_HIGH = 0.66


def collect_images(images_dir: Path) -> list[Path]:
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def run_dataset(images_dir: Path) -> list[dict[str, Any]]:
    weights_path = find_weights_path()
    if weights_path is None:
        raise SystemExit(
            "No trained YOLOv11 weights found under runs/yolov11/. "
            "Set ROAD_DAMAGE_WEIGHTS or train a model first."
        )
    config = load_config()
    predictor = YOLOv11Predictor(weights_path, config)

    images = collect_images(images_dir)
    if not images:
        raise SystemExit(f"No images found under {images_dir}")

    print(f"Loaded weights: {weights_path}")
    print(f"Found {len(images)} images under {images_dir}\n")

    rows: list[dict[str, Any]] = []
    for i, image_path in enumerate(images, start=1):
        frame = read_image_bgr(image_path)
        if frame is None:
            print(f"  [skip] could not read {image_path}")
            continue
        h, w = frame.shape[:2]
        detections = predictor.predict_frame(frame)
        for det in detections:
            area_fraction = det.mask_area / (h * w)
            raw = area_fraction * det.confidence
            rows.append({
                "image": str(image_path.relative_to(images_dir)),
                "frame_w": w,
                "frame_h": h,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "mask_area_px": det.mask_area,
                "area_fraction": area_fraction,
                "raw": raw,
            })
        if i % 25 == 0 or i == len(images):
            print(f"  processed {i}/{len(images)} images, {len(rows)} detections so far")

    return rows


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    pcts = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    return {f"p{p}": float(np.percentile(values, p)) for p in pcts}


def label_for(score: float, low: float, high: float) -> str:
    if score < low:
        return "LOW"
    if score < high:
        return "MEDIUM"
    return "HIGH"


def breakdown(scores: np.ndarray, low: float, high: float) -> dict[str, int]:
    counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    for s in scores:
        counts[label_for(s, low, high)] += 1
    return counts


def print_breakdown(title: str, counts: dict[str, int], total: int) -> None:
    print(f"\n{title}")
    for label in ("LOW", "MEDIUM", "HIGH"):
        n = counts[label]
        pct = (n / total * 100) if total else 0.0
        print(f"  {label:7s} {n:5d}  ({pct:5.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", required=True, type=Path, help="Directory of real road images to analyse (searched recursively).")
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional path to dump every detection's raw numbers as CSV.")
    parser.add_argument("--low-pct", type=float, default=50.0, help="Percentile of raw_i to use as the new LOW/MEDIUM boundary (default: 50th).")
    parser.add_argument("--mid-pct", type=float, default=85.0, help="Percentile of raw_i to use as the new MEDIUM/HIGH boundary (default: 85th).")
    parser.add_argument("--high-pct", type=float, default=95.0, help="Percentile of raw_i that should map to score ~1.0, used to derive the new scale factor (default: 95th).")
    args = parser.parse_args()

    rows = run_dataset(args.images_dir)
    if not rows:
        raise SystemExit("No detections were produced across the dataset — nothing to calibrate against.")

    raw = np.array([r["raw"] for r in rows])
    current_scores = np.clip(raw * CURRENT_SCALE, 0, 1)

    print("\n" + "=" * 70)
    print(f"DETECTIONS ANALYSED: {len(rows)} across {len(set(r['image'] for r in rows))} images")
    print("=" * 70)

    print("\nDistribution of raw_i = (mask_area / frame_area) * confidence  [pre-scaling]")
    for k, v in percentile_summary(raw).items():
        print(f"  {k:>4s}: {v:.6f}")
    print(f"  mean: {raw.mean():.6f}   std: {raw.std():.6f}")

    print("\nDistribution of CURRENT score = clip(raw_i * 5, 0, 1)")
    for k, v in percentile_summary(current_scores).items():
        print(f"  {k:>4s}: {v:.6f}")

    current_counts = breakdown(current_scores, CURRENT_LOW, CURRENT_HIGH)
    print_breakdown(
        f"BEFORE  (k={CURRENT_SCALE}, low={CURRENT_LOW}, high={CURRENT_HIGH}) — current config.yaml",
        current_counts, len(rows),
    )

    p_low = np.percentile(raw, args.low_pct)
    p_mid = np.percentile(raw, args.mid_pct)
    p_high = np.percentile(raw, args.high_pct)

    if p_high <= 0:
        raise SystemExit(
            "The high percentile of raw_i is 0 — too few/too-small detections "
            "in this dataset to calibrate against. Use a larger or more "
            "representative image set."
        )

    k_new = 1.0 / p_high
    low_new = round(float(np.clip(p_low * k_new, 0, 1)), 4)
    high_new = round(float(np.clip(p_mid * k_new, 0, 1)), 4)
    k_new = round(k_new, 4)

    new_scores = np.clip(raw * k_new, 0, 1)
    new_counts = breakdown(new_scores, low_new, high_new)

    print("\n" + "-" * 70)
    print("RECOMMENDED CALIBRATION (derived from this dataset's percentiles)")
    print("-" * 70)
    print(f"  new scale factor : k       = {k_new}   (1 / P{args.high_pct:.0f} of raw_i)")
    print(f"  new low threshold: low     = {low_new}  (score at P{args.low_pct:.0f} of raw_i under k)")
    print(f"  new high threshold: high   = {high_new}  (score at P{args.mid_pct:.0f} of raw_i under k)")
    print_breakdown("AFTER  (recommended)", new_counts, len(rows))

    print("\n" + "=" * 70)
    print("Update config.yaml:")
    print(f"  geotagging.severity_low_threshold: {low_new}")
    print(f"  geotagging.severity_high_threshold: {high_new}")
    print(f"And src/geotagging/severity.py's raw * 5  ->  raw * {k_new}")
    print("=" * 70)

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["current_score", "current_label", "new_score", "new_label"])
            writer.writeheader()
            for r, cs, ns in zip(rows, current_scores, new_scores):
                writer.writerow({
                    **r,
                    "current_score": round(float(cs), 4),
                    "current_label": label_for(cs, CURRENT_LOW, CURRENT_HIGH),
                    "new_score": round(float(ns), 4),
                    "new_label": label_for(ns, low_new, high_new),
                })
        print(f"\nPer-detection CSV written to {args.csv_out}")


if __name__ == "__main__":
    main()
