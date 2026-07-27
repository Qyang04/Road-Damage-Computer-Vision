"""Record reviewed Stage-B RDD source/class decisions without changing COCO."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stage_b_rdd_decision import (  # noqa: E402
    record_stage_b_rdd_decision,
)


def main(argv: list[str] | None = None) -> int:
    """Record the reviewed RDD policy and return a process-style status code."""

    args = _parse_args(argv)
    try:
        report = record_stage_b_rdd_decision(
            splits_dir=args.splits_dir,
            quarantine_manifest_path=args.quarantine_manifest,
            review_manifest_path=args.review_manifest,
            review_archive_path=args.review_archive,
            review_archive_sha256=args.review_archive_sha256,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Stage-B RDD source/class decision recorded")
    print(
        f"Summary: rejected: {summary['rejected']}; "
        f"quarantined: {summary['quarantined']}; "
        f"changed to rejected: {summary['changed_to_rejected']}"
    )
    print("[INFO] No dataset file was changed; Training dataset ready: NO")
    print(f"[OK] Manifest: {destination / 'rdd_decision_manifest.json'}")
    print(f"[OK] Summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record the reviewed Stage-B RDD source/class policy against exact "
            "R3 and gallery evidence without changing data/splits."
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
        help="R3 quarantine_manifest.json used to build the RDD gallery",
    )
    parser.add_argument(
        "--review-manifest",
        required=True,
        help="RDD gallery manifest.json that was manually reviewed",
    )
    parser.add_argument(
        "--review-archive",
        required=True,
        help="Reviewed RDD gallery tar archive",
    )
    parser.add_argument(
        "--review-archive-sha256",
        required=True,
        help="SHA-256 of the manually reviewed RDD gallery archive",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_rdd_decision",
        help="New evidence directory outside data/splits",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
