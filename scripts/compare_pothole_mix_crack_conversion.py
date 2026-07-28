"""Compare frozen-scope Pothole-Mix crack masks without changing data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pothole_mix_conversion_comparison import (  # noqa: E402
    compare_pothole_mix_crack_conversion,
)


def main(argv: list[str] | None = None) -> int:
    """Run the read-only source conversion comparison."""

    args = _parse_args(argv)
    try:
        result = compare_pothole_mix_crack_conversion(
            archive_path=args.archive,
            expected_sha256=args.archive_sha256,
            audit_report_path=args.audit_report,
            taxonomy_decision_manifest_path=args.taxonomy_decision_manifest,
            output_dir=args.output_dir,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            min_area=args.min_area,
            current_merge_gap_px=args.current_merge_gap_px,
            progress_callback=lambda message: print(f"[INFO] {message}"),
        )
    except (
        FileNotFoundError,
        FileExistsError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report = result["report"]
    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Pothole-Mix crack conversion comparison completed")
    print(
        f"Summary: pairs: {summary['pairs']}; "
        f"Pothole pairs excluded: {summary['excluded_pothole_pairs']}"
    )
    print("[INFO] No archive member was extracted; Training dataset ready: NO")
    print(f"[OK] Report: {destination / 'comparison_report.json'}")
    print(f"[OK] Gallery manifest: {destination / 'manifest.json'}")
    print(f"[OK] Review summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw semantic crack masks with no-dilation and current "
            "seven-pixel-dilation conversion directly from the selected ZIP."
        )
    )
    parser.add_argument(
        "--archive",
        required=True,
        help="SHA-frozen selected Pothole-Mix ZIP",
    )
    parser.add_argument(
        "--archive-sha256",
        required=True,
        help="Expected SHA-256 of the selected ZIP",
    )
    parser.add_argument(
        "--audit-report",
        required=True,
        help="Reviewed Pothole-Mix audit_report.json",
    )
    parser.add_argument(
        "--taxonomy-decision-manifest",
        required=True,
        help="Reviewed three-class taxonomy_decision_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/pothole_mix_crack_conversion_comparison",
        help="New read-only evidence directory",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=12,
        help="Diagnostic comparison previews per crack class",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic gallery fill seed",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=64.0,
        help="Current post-conversion minimum contour area",
    )
    parser.add_argument(
        "--current-merge-gap-px",
        type=int,
        default=7,
        help="Current elliptical dilation kernel width",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
