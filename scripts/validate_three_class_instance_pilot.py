"""Validate returned human COCO labels for the true-instance pilot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.instance_annotation_validation import (  # noqa: E402
    validate_true_instance_annotation_pilot,
)


def main(argv: list[str] | None = None) -> int:
    """Validate one human export and return a process-style status."""

    args = _parse_args(argv)
    try:
        report = validate_true_instance_annotation_pilot(
            pilot_dir=args.pilot_dir,
            annotations_path=args.annotations,
            output_dir=args.output_dir,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    summary = report["summary"]
    destination = Path(args.output_dir).expanduser().resolve()
    print("[OK] Three-class human instance annotations validated")
    print(
        f"Summary: images: {summary['images']}; "
        f"instances: {summary['annotations']}; "
        f"max instances: {summary['maximum_instances_per_image']}"
    )
    print("[INFO] Machine validation: PASSED")
    print("[INFO] Human overlay review: PENDING")
    print("[INFO] Training dataset ready: NO")
    print(f"[OK] Validation: {destination}")
    print(f"[OK] Report: {destination / 'validation_report.json'}")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot-dir",
        default="outputs/stage_b_true_instance_annotation_pilot_v1",
    )
    parser.add_argument("--annotations", required=True)
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_true_instance_annotation_validation_v1",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
