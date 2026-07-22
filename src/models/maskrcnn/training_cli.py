"""Command-line launcher for Mask R-CNN two-phase training.

Mirrors Track B's ``src.models.yolov11.training_cli``: ``--mode stub`` runs the
C2a plumbing pass on the 20-image stub, ``--mode real`` runs the locked
5,000 + 20,000-iteration training once CP1's ``data/splits`` exists.

``--phase`` lets the two real phases run as separate HPC jobs (phase 2 finds
phase 1's checkpoint in the shared work dir on its own), so a queue walltime
limit never kills a combined run halfway through phase 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import yaml

from src.models.maskrcnn.trainer import (
    DEFAULT_TRAIN_ANN,
    DEFAULT_WORK_DIR,
    train,
    train_phase,
    train_stub,
)


def main(
    argv: list[str] | None = None,
    *,
    train_func: Callable[..., Any] = train,
    train_phase_func: Callable[..., Any] = train_phase,
    train_stub_func: Callable[..., Any] = train_stub,
) -> int:
    """Run the Mask R-CNN training launcher."""

    run_from_args(
        argv,
        train_func=train_func,
        train_phase_func=train_phase_func,
        train_stub_func=train_stub_func,
    )
    return 0


def run_from_args(
    argv: list[str] | None = None,
    *,
    train_func: Callable[..., Any] = train,
    train_phase_func: Callable[..., Any] = train_phase,
    train_stub_func: Callable[..., Any] = train_stub,
) -> Any:
    args = _parse_args(argv)
    config = _load_config(args.config)

    if args.mode == "stub":
        return train_stub_func(
            config,
            data_root=config["paths"]["data_stub"],
            work_dir=args.work_dir,
        )

    data_root = Path(args.data_root or config["paths"]["data_splits"])
    train_ann_path = data_root / DEFAULT_TRAIN_ANN
    if not train_ann_path.is_file():
        raise FileNotFoundError(
            f"CP1 real dataset is not ready: expected {train_ann_path}"
        )

    if args.phase == "both":
        return train_func(config, data_root=data_root, work_dir=args.work_dir)
    return train_phase_func(
        config,
        int(args.phase),
        data_root=data_root,
        work_dir=args.work_dir,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("stub", "real"),
        required=True,
        help="Use 'stub' for C2a plumbing or 'real' after CP1 data is ready.",
    )
    parser.add_argument(
        "--phase",
        choices=("1", "2", "both"),
        default="both",
        help="Real mode only: run one phase per job, or both back to back.",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--data-root",
        default=None,
        help="COCO split root. Defaults to config paths.data_splits.",
    )
    parser.add_argument(
        "--work-dir",
        default=DEFAULT_WORK_DIR,
        help="Output root; phases write to <work-dir>/phase{1,2}.",
    )
    return parser.parse_args(argv)


def _load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


if __name__ == "__main__":
    raise SystemExit(main())
