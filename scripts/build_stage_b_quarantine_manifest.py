"""Build a read-only R3 annotation-disposition manifest from R1/R2 evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stage_b_quarantine import (  # noqa: E402
    build_stage_b_quarantine_manifest,
)


def main(argv: list[str] | None = None) -> int:
    """Run the dry-run classifier and return a process-style status code."""

    args = _parse_args(argv)
    try:
        report = build_stage_b_quarantine_manifest(
            splits_dir=args.splits_dir,
            audit_report_path=args.audit_report,
            provenance_report_path=args.provenance_report,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    output_dir = Path(args.output_dir).resolve()
    print("[OK] Stage-B R3 read-only quarantine dry run completed")
    print(
        f"Summary: retained: {summary['retained']}; "
        f"quarantined: {summary['quarantined']}; "
        f"rejected: {summary['rejected']}"
    )
    print("[INFO] No dataset file was changed; training dataset ready: NO")
    print(f"[OK] Manifest: {output_dir / 'quarantine_manifest.json'}")
    print(f"[OK] Summary: {output_dir / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Join Stage-B R1 geometry and R2 provenance evidence to propose "
            "annotation dispositions without changing data/splits."
        )
    )
    parser.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Frozen Stage-B COCO split directory",
    )
    parser.add_argument(
        "--audit-report",
        required=True,
        help="R1 audit_report.json matching the frozen splits",
    )
    parser.add_argument(
        "--provenance-report",
        required=True,
        help="R2 provenance_report.json matching the frozen splits",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_quarantine_dry_run",
        help="New evidence directory outside the dataset",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
