"""Run one real CP1 batch through MiT-Mask2Former loss and backward."""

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

from src.models.mit_mask2former.dataset import (  # noqa: E402
    InstanceDatasetSpec,
)
from src.models.mit_mask2former.contracts import (  # noqa: E402
    class_names_from_config,
)
from src.models.mit_mask2former.real_batch_fixture import (  # noqa: E402
    run_real_batch_fixture,
)


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., dict[str, object]] = run_real_batch_fixture,
) -> int:
    """Run the real-batch gate and return a process-style status code."""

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
            device=args.device,
            image_size=args.image_size,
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
    print(f"Dataset: {json.dumps(report.get('dataset', {}), sort_keys=True)}")
    print(f"Config: {json.dumps(report.get('config', {}), sort_keys=True)}")
    print(f"Batch: {json.dumps(report.get('batch', {}), sort_keys=True)}")
    print(f"Losses: {json.dumps(report.get('losses', {}), sort_keys=True)}")
    print(
        "Evidence: "
        f"total_loss={report.get('total_loss')} "
        f"gradient_tensors={report.get('gradient_tensors')} "
        f"gradient_groups={json.dumps(report.get('gradient_groups', {}), sort_keys=True)} "
        f"peak_vram_mib={report.get('peak_vram_mib')} "
        f"optimizer_step={report.get('optimizer_step')}"
    )
    print(f"Report: {output.resolve()}")
    if report.get("status") == "pass":
        print("[OK] Real CP1 MiT-Mask2Former batch gate passed")
    else:
        print("[FAIL] Real CP1 MiT-Mask2Former batch gate failed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--dataset-name", default="current-cp1-train")
    parser.add_argument("--data-root", type=Path, default=Path("data/splits"))
    parser.add_argument("--ann-file", default="train/annotations.json")
    parser.add_argument("--image-prefix", default="train/images")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports/mit_mask2former_real_batch.json"),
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
