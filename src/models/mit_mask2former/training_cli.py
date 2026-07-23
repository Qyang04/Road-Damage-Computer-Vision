"""CLI for build, one-step smoke, and bounded engineering overfit training."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import json
from pathlib import Path
import sys
from typing import Any

import yaml

from .dataset import InstanceDatasetSpec
from .contracts import class_names_from_config
from .trainer import execute_overfit_run


TrainingRunner = Callable[..., dict[str, object]]


def main(
    argv: list[str] | None = None,
    *,
    runner: TrainingRunner = execute_overfit_run,
) -> int:
    """Execute the requested bounded training mode."""

    try:
        args = _parse_args(argv)
        if args.resume and args.mode != "overfit":
            raise ValueError("--resume is only valid with --mode overfit")
        if args.device != 0:
            raise ValueError("the initial single-L4 training device must be 0")
        config = _load_project_config(args.config)
        class_names = class_names_from_config(config)
        spec = InstanceDatasetSpec(
            name=args.dataset_name,
            data_root=args.data_root,
            ann_file=args.ann_file,
            image_prefix=args.image_prefix,
            classes=class_names,
        )
        work_dir = args.work_dir or Path(
            "runs/mit_mask2former/smoke"
            if args.mode == "smoke"
            else "runs/mit_mask2former/overfit"
        )
        report = runner(
            config,
            spec,
            manifest_path=args.subset_manifest,
            pretrained_checkpoint=args.checkpoint,
            work_dir=work_dir,
            mode=args.mode,
            resume=args.resume,
            device=args.device,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"Mode: {report.get('mode')}")
        print(f"Config: {report.get('config_path')}")
        print(f"Run manifest: {report.get('run_manifest')}")
        if report.get("latest_checkpoint"):
            print(f"Latest checkpoint: {report['latest_checkpoint']}")
        print(f"[OK] MiT-Mask2Former {args.mode} gate passed")
    return 0 if report.get("status") == "pass" else 2


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("build", "smoke", "overfit"), required=True)
    parser.add_argument("--dataset-name", default="current-cp1-overfit")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/splits"))
    parser.add_argument("--ann-file", default="mit_mask2former_overfit/annotations.json")
    parser.add_argument("--image-prefix", default="train/images")
    parser.add_argument(
        "--subset-manifest",
        type=Path,
        default=Path("data/splits/mit_mask2former_overfit/manifest.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("pretrained/mit_b0_20220624-7e0fe6dd.pth"),
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def _load_project_config(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"project config not found: {path.resolve()}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("project config root must be a mapping")
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
