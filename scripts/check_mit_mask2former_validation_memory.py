"""Run the largest-image MiT-Mask2Former validation-memory gate."""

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

from src.models.mit_mask2former.contracts import (  # noqa: E402
    class_names_from_config,
)
from src.models.mit_mask2former.dataset import (  # noqa: E402
    InstanceDatasetSpec,
)
from src.models.mit_mask2former.validation_memory import (  # noqa: E402
    execute_validation_memory_gate,
)


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., dict[str, object]] = execute_validation_memory_gate,
) -> int:
    """Run the validation-memory gate and return a process-style status code."""

    args = _parse_args(argv)
    try:
        project_config = _load_project_config(args.config)
        classes = class_names_from_config(project_config)
        train_spec = InstanceDatasetSpec(
            name=f"{args.dataset_name}-train",
            data_root=args.data_root,
            ann_file=args.train_ann_file,
            image_prefix=args.train_image_prefix,
            classes=classes,
        )
        validation_spec = InstanceDatasetSpec(
            name=f"{args.dataset_name}-validation",
            data_root=args.data_root,
            ann_file=args.val_ann_file,
            image_prefix=args.val_image_prefix,
            classes=classes,
        )
        report = runner(
            project_config,
            train_spec,
            validation_spec=validation_spec,
            image_id=args.image_id,
            pretrained_checkpoint=args.checkpoint,
            work_dir=args.work_dir,
            device=args.device,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report, args.output)
    return 0 if report.get("status") == "pass" else 2


def _print_human_report(report: dict[str, object], output: Path) -> None:
    print(
        "Target: "
        f"image_id={report.get('image_id')} "
        f"original_shape={report.get('original_shape')} "
        f"queries={report.get('query_count')}"
    )
    print(
        "Estimated query masks: "
        f"fp32={report.get('estimated_fp32_query_masks_gib')} GiB "
        f"fp16={report.get('estimated_fp16_query_masks_gib')} GiB"
    )
    print(
        "Measured VRAM: "
        f"peak={report.get('peak_vram_mib')} MiB "
        f"headroom={report.get('vram_headroom_percent')}% "
        f"(required={report.get('required_headroom_percent')}%)"
    )
    print(f"Report: {output.resolve()}")
    if report.get("status") == "pass":
        print("[OK] Validation-memory gate passed")
    else:
        print("[FAIL] Validation-memory gate failed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--dataset-name", default="stage-b-six-class-full-v1")
    parser.add_argument("--data-root", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--train-ann-file",
        default="train/annotations.json",
    )
    parser.add_argument("--train-image-prefix", default="train/images")
    parser.add_argument("--val-ann-file", default="val/annotations.json")
    parser.add_argument("--val-image-prefix", default="val/images")
    parser.add_argument("--image-id", type=int, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("pretrained/mit_b0_20220624-7e0fe6dd.pth"),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("runs/mit_mask2former/validation_memory_gate"),
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/reports/mit_mask2former_validation_memory.json"
        ),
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
