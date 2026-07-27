"""Reconstruct Stage-B image/annotation provenance without changing the dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.stage_b_provenance import reconstruct_stage_b_provenance  # noqa: E402
from src.data.stage_b_provenance_sources import (  # noqa: E402
    discover_default_source_specs,
)


def main(argv: list[str] | None = None) -> int:
    """Run provenance reconstruction and return a process-style status code."""

    args = _parse_args(argv)
    data_root = Path(args.data_root)
    splits_dir = Path(args.splits_dir) if args.splits_dir else data_root / "splits"
    specs, discovery = discover_default_source_specs(data_root)
    try:
        report = reconstruct_stage_b_provenance(
            splits_dir,
            args.output_dir,
            source_specs=specs,
            source_discovery=discovery,
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    output_dir = Path(args.output_dir).resolve()
    print("[OK] Stage-B read-only provenance reconstruction completed")
    print(
        f"Summary: resolved images: {summary['images_resolved']}/"
        f"{summary['images_total']}; resolved annotations: "
        f"{summary['annotations_resolved']}/{summary['annotations_total']}"
    )
    print(
        f"R2 exit gate: "
        f"{'PASSED' if summary['r2_exit_gate_passed'] else 'NOT PASSED'}"
    )
    print(f"[OK] Report: {output_dir / 'provenance_report.json'}")
    print(f"[OK] Summary: {output_dir / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Stage-B provenance reconstruction using exact source-image "
            "hashes and annotation geometry."
        )
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Data root containing splits/, raw/, and optionally prepared/",
    )
    parser.add_argument(
        "--splits-dir",
        default=None,
        help="Override the frozen split directory (default: <data-root>/splits)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_provenance",
        help="New report directory outside the dataset",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
