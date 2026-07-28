"""Audit the selected Pothole-Mix ZIP without extracting or changing data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pothole_mix_source_audit import (  # noqa: E402
    audit_pothole_mix_selected_archive,
)


def main(argv: list[str] | None = None) -> int:
    """Run the selected-source audit and return a process-style status code."""

    args = _parse_args(argv)
    try:
        result = audit_pothole_mix_selected_archive(
            archive_path=args.archive,
            expected_sha256=args.archive_sha256,
            output_dir=args.output_dir,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            progress_callback=lambda message: print(f"[INFO] {message}"),
        )
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report = result["report"]
    pairing = report["pairing"]
    totals = report["totals"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Pothole-Mix selected ZIP read-only audit completed")
    print(
        f"Summary: pairs: {pairing['pairs']}; "
        f"exact pairs: {pairing['exact_pairs']}; "
        f"alias pairs: {pairing['alias_pairs']}; "
        f"dimension mismatches: {totals['dimension_mismatches']}; "
        f"empty inferred masks: {totals['empty_by_background_inference']}; "
        f"max raw components: {totals['maximum_raw_components']}"
    )
    print("[INFO] No archive member was extracted; Training dataset ready: NO")
    print(f"[OK] Report: {destination / 'audit_report.json'}")
    print(f"[OK] Gallery manifest: {destination / 'manifest.json'}")
    print(f"[OK] Review summary: {destination / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit every manually selected Pothole-Mix image/mask pair directly "
            "from verified ZIP bytes and render deterministic raw-mask overlays."
        )
    )
    parser.add_argument(
        "--archive",
        required=True,
        help="Manually selected Pothole-Mix ZIP archive",
    )
    parser.add_argument(
        "--archive-sha256",
        required=True,
        help="Expected lowercase SHA-256 for the selected archive",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/pothole_mix_selected_audit",
        help="New evidence directory; archive members are never extracted",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=12,
        help="Maximum deterministic raw-mask previews per class",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic preview-selection seed",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
