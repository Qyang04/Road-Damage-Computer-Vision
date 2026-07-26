"""Audit frozen Stage-B COCO splits and generate deterministic GT previews."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stage_b_mask_audit import (  # noqa: E402
    DEFAULT_LOW_COVERAGE_THRESHOLD,
    DEFAULT_NEAR_RECTANGLE_COVERAGE,
    DEFAULT_QUERY_CAPACITY,
    generate_stage_b_mask_audit,
)


def main(argv: list[str] | None = None) -> int:
    """Run the audit and return a process-style status code."""

    args = _parse_args(argv)
    try:
        result = generate_stage_b_mask_audit(
            args.splits_dir,
            args.output_dir,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            near_rectangle_coverage=args.near_rectangle_coverage,
            low_coverage_threshold=args.low_coverage_threshold,
            query_capacity=args.query_capacity,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report = result["report"]
    totals = report["totals"]
    output_dir = Path(args.output_dir).resolve()
    print("[OK] Stage-B read-only mask audit completed")
    print(
        "Summary: "
        f"images: {totals['images']}, "
        f"annotations: {totals['annotations']}, "
        f"exact rectangles: {totals['exact_bbox_rectangles']}, "
        f"near rectangles: {totals['near_bbox_rectangles']}, "
        f"invalid polygons: {totals['invalid_polygon_annotations']}"
    )
    print(f"[OK] Report: {output_dir / 'audit_report.json'}")
    print(f"[OK] Gallery manifest: {output_dir / 'manifest.json'}")
    print(f"[OK] Review summary: {output_dir / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Stage-B COCO geometry/provenance audit with deterministic "
            "per-class ground-truth previews."
        )
    )
    parser.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Dataset root containing train/val/test annotations.json and images/",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_mask_audit",
        help="New output directory; it must be outside the dataset and not already exist",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=12,
        help="Maximum deterministic preview count per class (default: 12)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic review-sampling seed (default: 42)",
    )
    parser.add_argument(
        "--near-rectangle-coverage",
        type=float,
        default=DEFAULT_NEAR_RECTANGLE_COVERAGE,
        help="Minimum bbox coverage for a low-vertex near-rectangle flag",
    )
    parser.add_argument(
        "--low-coverage-threshold",
        type=float,
        default=DEFAULT_LOW_COVERAGE_THRESHOLD,
        help="Coverage below which an annotation receives a diagnostic flag",
    )
    parser.add_argument(
        "--query-capacity",
        type=int,
        default=DEFAULT_QUERY_CAPACITY,
        help="Instance count above which an image is reported (default: 100)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
