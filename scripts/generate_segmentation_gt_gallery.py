"""Generate deterministic ground-truth previews from an audited raw COCO set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.segmentation_gallery import generate_ground_truth_gallery  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run the gallery command and return a process-style status code."""

    args = _parse_args(argv)
    try:
        output_dir = Path(args.output_dir).resolve()
        manifest = generate_ground_truth_gallery(
            args.raw_dir,
            args.audit_json,
            output_dir,
        )
    except (FileNotFoundError, FileExistsError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"[OK] Rendered {manifest['summary']['previews']} " f"ground-truth preview(s)"
    )
    print(f"[OK] Gallery: {output_dir}")
    print(f"[OK] Manifest: {output_dir / 'manifest.json'}")
    print(f"[OK] Summary: {output_dir / 'summary.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument(
        "--audit-json",
        default="outputs/reports/segmentation_source_audit.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/segmentation_gt_review",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
