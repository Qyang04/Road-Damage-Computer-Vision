"""Prepare the deterministic engineering-only MiT-Mask2Former overfit subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mit_mask2former.overfit_subset import (  # noqa: E402
    DEFAULT_OVERFIT_IMAGES,
    DEFAULT_OVERFIT_SEED,
    create_overfit_subset,
)
from src.models.mit_mask2former.contracts import (  # noqa: E402
    class_names_from_config,
)


def main(argv: list[str] | None = None) -> int:
    """Write the subset and return a process-style status code."""

    args = _parse_args(argv)
    try:
        project_config = _load_project_config(args.config)
        report = create_overfit_subset(
            args.source_annotations,
            args.output_annotations,
            args.manifest,
            subset_size=args.subset_size,
            seed=args.seed,
            classes=class_names_from_config(project_config),
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"Subset: {args.output_annotations.resolve()}")
        print(f"Manifest: {args.manifest.resolve()}")
        print(f"Images: {report['subset_size']}")
        print(f"Image IDs: {report['selected_image_ids']}")
        print("[OK] MiT-Mask2Former overfit subset prepared")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--source-annotations",
        type=Path,
        default=Path("data/splits/train/annotations.json"),
    )
    parser.add_argument(
        "--output-annotations",
        type=Path,
        default=Path("data/splits/mit_mask2former_overfit/annotations.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/splits/mit_mask2former_overfit/manifest.json"),
    )
    parser.add_argument("--subset-size", type=int, default=DEFAULT_OVERFIT_IMAGES)
    parser.add_argument("--seed", type=int, default=DEFAULT_OVERFIT_SEED)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def _load_project_config(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"project config not found: {path.resolve()}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("project config root must be a mapping")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
