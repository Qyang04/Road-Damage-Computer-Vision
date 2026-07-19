"""Generate a deterministic, read-only audit of raw COCO mask geometry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.segmentation_quality import (  # noqa: E402
    audit_raw_annotations,
    find_raw_annotation_files,
    format_audit_json,
)


def main(argv: list[str] | None = None) -> int:
    """Run the audit CLI and return a process-style status code."""

    args = _parse_args(argv)
    try:
        raw_dir = Path(args.raw_dir).resolve()
        output_path = Path(args.output).resolve()
        input_files = find_raw_annotation_files(raw_dir)
        if output_path in input_files:
            raise ValueError(f"Output path is the same as an input COCO file: {output_path}")
        if output_path.is_relative_to(raw_dir):
            raise ValueError(
                f"Output report cannot be inside the raw dataset directory: {output_path}"
            )
        if output_path.exists():
            raise FileExistsError(f"Output report already exists: {output_path}")

        report = audit_raw_annotations(raw_dir)
        payload = format_audit_json(report)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8", newline="\n") as output_file:
            output_file.write(payload)
    except (FileNotFoundError, FileExistsError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"[OK] Audited {len(report['inputs'])} COCO file(s), "
        f"{report['totals']['annotations']} annotation(s)"
    )
    print(f"[OK] Report: {output_path}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Raw Roboflow root containing <source>/<split>/_annotations.coco.json",
    )
    parser.add_argument(
        "--output",
        default="outputs/reports/segmentation_source_audit.json",
        help="New JSON report path; existing files are never overwritten",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
