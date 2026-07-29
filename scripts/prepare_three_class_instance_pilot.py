"""Prepare the balanced 20-image human true-instance annotation pilot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.instance_annotation_pilot import (  # noqa: E402
    prepare_true_instance_annotation_pilot,
)


def main(argv: list[str] | None = None) -> int:
    """Publish the pilot package and return a process-style status."""

    args = _parse_args(argv)
    try:
        manifest = prepare_true_instance_annotation_pilot(
            dataset_root=args.dataset_root,
            subset_annotations_path=args.subset_annotations,
            subset_manifest_path=args.subset_manifest,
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
    summary = manifest["summary"]
    destination = Path(args.output_dir).expanduser().resolve()
    print("[OK] Three-class true-instance annotation pilot prepared")
    print(
        f"Summary: images: {summary['images']}; "
        f"proxy references: {summary['proxy_instances']}"
    )
    print("[INFO] Human annotation status: PENDING")
    print("[INFO] Existing dataset changed: NO")
    print("[INFO] Training dataset ready: NO")
    print(f"[OK] Pilot: {destination}")
    print(f"[OK] Manifest: {destination / 'manifest.json'}")
    print(f"[OK] Protocol: {destination / 'annotation_protocol.md'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default="data/stage_b_three_class_v1",
    )
    parser.add_argument(
        "--subset-annotations",
        default=(
            "data/stage_b_three_class_v1/"
            "mit_mask2former_overfit_balanced_v3/annotations.json"
        ),
    )
    parser.add_argument(
        "--subset-manifest",
        default=(
            "data/stage_b_three_class_v1/"
            "mit_mask2former_overfit_balanced_v3/manifest.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/stage_b_true_instance_annotation_pilot_v1",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
