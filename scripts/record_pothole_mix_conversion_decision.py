"""Record the accepted Pothole-Mix proxy-instance policy without changing data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pothole_mix_conversion_decision import (  # noqa: E402
    record_pothole_mix_conversion_decision,
)


def main(argv: list[str] | None = None) -> int:
    """Record the evidence-bound conversion-policy decision."""

    args = _parse_args(argv)
    try:
        report = record_pothole_mix_conversion_decision(
            comparison_report_path=args.comparison_report,
            comparison_manifest_path=args.comparison_manifest,
            comparison_review_archive_path=args.comparison_review_archive,
            comparison_review_archive_sha256=(
                args.comparison_review_archive_sha256
            ),
            accept_current_seven_pixel_conversion=(
                args.accept_current_seven_pixel_conversion
            ),
            accept_proxy_instance_rule=args.accept_proxy_instance_rule,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Pothole-Mix conversion policy recorded")
    print(
        f"Summary: candidate pairs: {summary['candidate_pairs']}; "
        "quarantined over capacity: "
        f"{summary['quarantined_over_capacity']}"
    )
    print("[INFO] No dataset file was changed; Training dataset ready: NO")
    print(
        "[OK] Manifest: "
        f"{destination / 'conversion_policy_decision_manifest.json'}"
    )
    print(f"[OK] Summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the reviewed seven-pixel Pothole-Mix proxy-instance "
            "conversion without changing source or split data."
        )
    )
    parser.add_argument(
        "--comparison-report",
        required=True,
        help="Reviewed comparison_report.json",
    )
    parser.add_argument(
        "--comparison-manifest",
        required=True,
        help="Reviewed comparison manifest.json",
    )
    parser.add_argument(
        "--comparison-review-archive",
        required=True,
        help="Reviewed comparison gallery tar archive",
    )
    parser.add_argument(
        "--comparison-review-archive-sha256",
        required=True,
        help="SHA-256 of the reviewed comparison gallery archive",
    )
    parser.add_argument(
        "--accept-current-seven-pixel-conversion",
        action="store_true",
        help="Explicitly accept the reviewed seven-pixel conversion",
    )
    parser.add_argument(
        "--accept-proxy-instance-rule",
        action="store_true",
        help="Explicitly accept semantic-mask-derived proxy instances",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/pothole_mix_conversion_policy_decision",
        help="New evidence directory outside all datasets",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
