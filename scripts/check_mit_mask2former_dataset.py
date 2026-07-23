"""Load one CP1 batch and render original/transformed ground-truth masks."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mit_mask2former.dataset_gate import (  # noqa: E402
    InstanceDatasetSpec,
    run_dataset_preview,
)
from src.models.mit_mask2former.contracts import (  # noqa: E402
    class_names_from_config,
)


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., dict[str, object]] = run_dataset_preview,
) -> int:
    """Run the dataset/GT preview gate and return a process-style status."""

    args = _parse_args(argv)
    try:
        project_config = _load_project_config(args.config)
        spec = InstanceDatasetSpec(
            name=args.dataset_name,
            data_root=args.data_root,
            ann_file=args.ann_file,
            image_prefix=args.image_prefix,
            classes=class_names_from_config(project_config),
        )
        report = runner(
            spec,
            output_dir=args.output_dir,
            image_size=args.image_size,
            image_id=args.image_id,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0 if report.get("status") == "pass" else 2


def _print_human_report(report: dict[str, object]) -> None:
    print(f"Dataset: {json.dumps(report.get('dataset', {}), sort_keys=True)}")
    print(f"Original GT: {json.dumps(report.get('original', {}), sort_keys=True)}")
    print(
        "Transformed GT: "
        f"{json.dumps(report.get('transformed', {}), sort_keys=True)}"
    )
    print(f"Outputs: {json.dumps(report.get('outputs', {}), sort_keys=True)}")
    if report.get("status") == "pass":
        print("[OK] MiT-Mask2Former dataset/GT preview gate passed")
    else:
        print("[FAIL] MiT-Mask2Former dataset/GT preview gate failed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--dataset-name", default="current-cp1-train")
    parser.add_argument("--data-root", type=Path, default=Path("data/splits"))
    parser.add_argument("--ann-file", default="train/annotations.json")
    parser.add_argument("--image-prefix", default="train/images")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mit_mask2former_dataset_review"),
    )
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--image-id",
        type=int,
        default=None,
        help="Optional COCO image ID to render instead of the first annotated image.",
    )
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
