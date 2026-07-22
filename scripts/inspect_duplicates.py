"""Build side-by-side review images for merge_sources' dedup decisions.

Reads data/merged/dedup_log.csv (written by src/data/merge_sources.py)
and saves sample pairs as single JPGs (dropped image on the left, kept
image on the right) so a human can judge whether the dedup threshold is
behaving. Samples are spread across the full Hamming-distance range,
because the highest distances are where false positives (different
scenes wrongly merged) would live.

Usage:
    python scripts/inspect_duplicates.py [--n 24]
Then copy outputs/dedup_review/ to Google Drive so it can be reviewed
outside Colab (see COLAB_SETUP_GUIDE.md).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAIR_HEIGHT = 360


def load_log(log_path: Path) -> list[dict]:
    with log_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["hamming_distance"] = int(row["hamming_distance"])
    return rows


def spread_sample(rows: list[dict], n: int) -> list[dict]:
    """Evenly sample across the distance range (worst cases included)."""
    rows = sorted(rows, key=lambda r: r["hamming_distance"])
    if len(rows) <= n:
        return rows
    indices = np.linspace(0, len(rows) - 1, n).astype(int)
    return [rows[i] for i in indices]


def side_by_side(dropped_path: str, kept_path: str) -> np.ndarray | None:
    left = cv2.imread(dropped_path)
    right = cv2.imread(kept_path)
    if left is None or right is None:
        return None

    def fit(img: np.ndarray) -> np.ndarray:
        scale = PAIR_HEIGHT / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * scale), PAIR_HEIGHT))

    left, right = fit(left), fit(right)
    divider = np.full((PAIR_HEIGHT, 4, 3), (0, 0, 255), dtype=np.uint8)
    return np.hstack([left, divider, right])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=24, help="pairs to sample")
    args = parser.parse_args()

    log_path = ROOT / "data" / "merged" / "dedup_log.csv"
    if not log_path.exists():
        print(
            f"{log_path} not found - either no duplicates were found by "
            "`python -m src.data.merge_sources` (nothing to review), or "
            "it hasn't been run yet."
        )
        return

    rows = load_log(log_path)
    if not rows:
        print("Dedup log is empty - no duplicates found across sources.")
        return

    dists = [r["hamming_distance"] for r in rows]
    print(f"{len(rows)} dedup decisions logged")
    print(f"Hamming distance distribution: min={min(dists)} "
          f"median={sorted(dists)[len(dists)//2]} max={max(dists)}")
    for bucket in range(0, 11, 2):
        n_bucket = sum(1 for d in dists if bucket <= d < bucket + 2)
        print(f"  distance {bucket}-{bucket + 1}: {n_bucket}")

    out_dir = ROOT / "outputs" / "dedup_review"
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for i, row in enumerate(spread_sample(rows, args.n)):
        pair = side_by_side(row["dropped_path"], row["kept_path"])
        if pair is None:
            print(f"[!] could not read pair: {row['dropped_path']}")
            continue
        name = f"pair_{i:02d}_dist{row['hamming_distance']:02d}.jpg"
        cv2.imwrite(str(out_dir / name), pair)
        written += 1

    print(f"[OK] {written} review images -> {out_dir}")
    print("Left = dropped duplicate, right = kept image. High-distance pairs")
    print("are the ones to scrutinise: if they show DIFFERENT scenes, re-run")
    print("the merge with a stricter threshold, e.g.:")
    print("    python -m src.data.merge_sources --threshold 4")


if __name__ == "__main__":
    main()
