"""Generate read-only review previews for RDD nonrectangular candidates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stage_b_rdd_review import (  # noqa: E402
    generate_stage_b_rdd_review_gallery,
)


def main(argv: list[str] | None = None) -> int:
    """Run gallery generation and return a process-style status code."""

    args = _parse_args(argv)
    try:
        manifest = generate_stage_b_rdd_review_gallery(
            splits_dir=args.splits_dir,
            quarantine_manifest_path=args.quarantine_manifest,
            provenance_report_path=args.provenance_report,
            output_dir=args.output_dir,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = manifest["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Stage-B RDD read-only review gallery completed")
    print(
        f"Candidates: {summary['candidate_annotations']}; "
        f"previews: {summary['previews']}"
    )
    print("[INFO] No annotation was retained. Training dataset ready: NO")
    print(f"[OK] Gallery: {destination}")
    print(f"[OK] Manifest: {destination / 'manifest.json'}")
    print(f"[OK] Summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render deterministic, class-stratified RDD nonrectangular candidate "
            "previews from verified R2/R3 evidence without changing data/splits."
        )
    )
    parser.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Frozen Stage-B COCO split directory",
    )
    parser.add_argument(
        "--quarantine-manifest",
        required=True,
        help="R3 quarantine_manifest.json matching the current splits",
    )
    parser.add_argument(
        "--provenance-report",
        required=True,
        help="R2 provenance_report.json referenced by the R3 manifest",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_rdd_review",
        help="New review-gallery directory outside the dataset",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=12,
        help="Maximum deterministic previews per eligible class",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic selection seed",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
