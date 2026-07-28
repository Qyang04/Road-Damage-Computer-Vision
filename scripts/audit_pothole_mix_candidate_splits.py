"""Audit support and near-duplicate risks before splitting crack candidates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pothole_mix_split_audit import (  # noqa: E402
    audit_pothole_mix_candidate_splits,
)


def main(argv: list[str] | None = None) -> int:
    """Run the read-only split-feasibility audit."""

    args = _parse_args(argv)
    try:
        report = audit_pothole_mix_candidate_splits(
            selected_archive_path=args.selected_archive,
            selected_archive_sha256=args.selected_archive_sha256,
            provenance_report_path=args.provenance_report,
            provenance_report_sha256=args.provenance_report_sha256,
            output_dir=args.output_dir,
            hamming_threshold=args.hamming_threshold,
            max_previews=args.max_previews,
            progress_callback=lambda message: print(f"[INFO] {message}"),
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Pothole-Mix split-feasibility audit completed")
    print(
        "Summary: "
        f"images: {summary['candidate_images']}; "
        f"near-duplicate pairs: {summary['near_duplicate_pairs']}; "
        f"zero-support cells: {summary['zero_support_cells']}"
    )
    print(
        "Original split reusable: "
        + ("YES" if summary["original_split_reuse_ready"] else "NO")
    )
    print(
        "Original split class-support gate: "
        + (
            "PASSED"
            if summary["original_split_support_gate_passed"]
            else "NOT PASSED"
        )
    )
    print("[INFO] No dataset split was written; Training dataset ready: NO")
    print(f"[OK] Report: {destination / 'split_audit_report.json'}")
    print(f"[OK] Manifest: {destination / 'manifest.json'}")
    print(f"[OK] Summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-archive", required=True)
    parser.add_argument("--selected-archive-sha256", required=True)
    parser.add_argument("--provenance-report", required=True)
    parser.add_argument("--provenance-report-sha256", required=True)
    parser.add_argument(
        "--output-dir",
        default="outputs/pothole_mix_candidate_split_audit",
    )
    parser.add_argument("--hamming-threshold", type=int, default=5)
    parser.add_argument("--max-previews", type=int, default=100)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
