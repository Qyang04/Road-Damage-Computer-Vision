"""Recover selected Pothole-Mix crack provenance without extracting ZIPs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pothole_mix_provenance import (  # noqa: E402
    reconstruct_pothole_mix_candidate_provenance,
)


def main(argv: list[str] | None = None) -> int:
    """Run exact image-plus-mask provenance reconstruction."""

    args = _parse_args(argv)
    try:
        report = reconstruct_pothole_mix_candidate_provenance(
            selected_archive_path=args.selected_archive,
            selected_archive_sha256=args.selected_archive_sha256,
            original_archive_path=args.original_archive,
            original_archive_sha256=args.original_archive_sha256,
            selected_audit_report_path=args.selected_audit_report,
            comparison_report_path=args.comparison_report,
            conversion_policy_manifest_path=args.conversion_policy_manifest,
            conversion_policy_manifest_sha256=(
                args.conversion_policy_manifest_sha256
            ),
            output_dir=args.output_dir,
            progress_callback=lambda message: print(f"[INFO] {message}"),
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Pothole-Mix candidate provenance reconstruction completed")
    print(
        f"Summary: resolved: {summary['candidate_resolved']}/"
        f"{summary['candidate_pairs']}; "
        f"ambiguous: {summary['candidate_ambiguous']}; "
        f"unresolved: {summary['candidate_unresolved']}"
    )
    print(
        "[INFO] No archive member was extracted; "
        "Training dataset ready: NO"
    )
    print(f"[OK] Report: {destination / 'provenance_report.json'}")
    print(f"[OK] Summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-archive", required=True)
    parser.add_argument("--selected-archive-sha256", required=True)
    parser.add_argument("--original-archive", required=True)
    parser.add_argument("--original-archive-sha256", required=True)
    parser.add_argument("--selected-audit-report", required=True)
    parser.add_argument("--comparison-report", required=True)
    parser.add_argument("--conversion-policy-manifest", required=True)
    parser.add_argument("--conversion-policy-manifest-sha256", required=True)
    parser.add_argument(
        "--output-dir",
        default="outputs/pothole_mix_candidate_provenance",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
