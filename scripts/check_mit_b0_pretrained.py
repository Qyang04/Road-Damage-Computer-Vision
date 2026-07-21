"""Validate and strictly load the official MiT-B0 ImageNet checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mit_mask2former.pretrained import (  # noqa: E402
    run_mit_b0_pretrained_gate,
)


DEFAULT_OUTPUT = "outputs/reports/mit_b0_pretrained.json"


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., dict[str, object]] = run_mit_b0_pretrained_gate,
) -> int:
    """Run the gate and return a shell-friendly status code."""

    args = _parse_args(argv)
    try:
        report = runner(
            Path(args.checkpoint),
            device=args.device,
            image_height=args.image_height,
            image_width=args.image_width,
        )
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if args.json:
            print(json.dumps(report, sort_keys=True))
        else:
            _print_report(report, output)
        return 0
    except Exception as error:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--image-width", type=int, default=160)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def _print_report(report: dict[str, object], output: Path) -> None:
    checkpoint = _dict(report.get("checkpoint"))
    loading = _dict(report.get("loading"))
    fixture = _dict(report.get("fixture"))
    print(f"Checkpoint: {json.dumps(checkpoint, sort_keys=True)}")
    print(f"Loading: {json.dumps(loading, sort_keys=True)}")
    print(f"Fixture: {json.dumps(fixture, sort_keys=True)}")
    print(f"Report: {output}")
    print("[OK] MiT-B0 pretrained checkpoint gate passed")


def _dict(value: Any) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


if __name__ == "__main__":
    raise SystemExit(main())
