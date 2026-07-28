"""Record the corrected Stage-B three-class taxonomy without changing data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stage_b_taxonomy_decision import (  # noqa: E402
    record_stage_b_taxonomy_decision,
)


def main(argv: list[str] | None = None) -> int:
    """Record the evidence-bound taxonomy decision."""

    args = _parse_args(argv)
    try:
        report = record_stage_b_taxonomy_decision(
            splits_dir=args.splits_dir,
            rdd_decision_manifest_path=args.rdd_decision_manifest,
            pothole_mix_audit_report_path=args.pothole_mix_audit_report,
            pothole_mix_review_manifest_path=args.pothole_mix_review_manifest,
            pothole_mix_review_archive_path=args.pothole_mix_review_archive,
            pothole_mix_review_archive_sha256=(
                args.pothole_mix_review_archive_sha256
            ),
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Stage-B three-class taxonomy decision recorded")
    print(
        f"Summary: rejected: {summary['rejected']}; "
        f"quarantined: {summary['quarantined']}; "
        f"changed to rejected: {summary['changed_to_rejected']}"
    )
    print("[INFO] No dataset file was changed; Training dataset ready: NO")
    print(
        f"[OK] Manifest: "
        f"{destination / 'taxonomy_decision_manifest.json'}"
    )
    print(f"[OK] Summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the corrected three-class Stage-B scope against reviewed "
            "RDD and Pothole-Mix evidence without changing data/splits."
        )
    )
    parser.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Frozen weak-label Stage-B split directory",
    )
    parser.add_argument(
        "--rdd-decision-manifest",
        required=True,
        help="Reviewed rdd_decision_manifest.json",
    )
    parser.add_argument(
        "--pothole-mix-audit-report",
        required=True,
        help="Reviewed Pothole-Mix audit_report.json",
    )
    parser.add_argument(
        "--pothole-mix-review-manifest",
        required=True,
        help="Reviewed Pothole-Mix manifest.json",
    )
    parser.add_argument(
        "--pothole-mix-review-archive",
        required=True,
        help="Reviewed Pothole-Mix gallery tar archive",
    )
    parser.add_argument(
        "--pothole-mix-review-archive-sha256",
        required=True,
        help="SHA-256 of the reviewed Pothole-Mix gallery archive",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_taxonomy_decision",
        help="New evidence directory outside data/splits",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
