"""Build and backpropagate through the official MMDetection Mask2Former."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mit_mask2former.official_fixture import (  # noqa: E402
    run_official_mask2former_fixture,
)


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., dict[str, object]] = run_official_mask2former_fixture,
) -> int:
    """Run the official E0 fixture and return a process-style status code."""

    args = _parse_args(argv)
    try:
        report = runner(device=args.device, image_size=args.image_size)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0 if report.get("status") == "pass" else 2


def _print_human_report(report: dict[str, object]) -> None:
    config = report.get("config", {})
    fixture = report.get("fixture", {})
    print(f"Config: {json.dumps(config, sort_keys=True)}")
    print(f"Fixture: {json.dumps(fixture, sort_keys=True)}")
    print(f"Losses: {json.dumps(report.get('losses', {}), sort_keys=True)}")
    print(
        "Evidence: "
        f"total_loss={report.get('total_loss')} "
        f"gradient_tensors={report.get('gradient_tensors')} "
        f"peak_vram_mib={report.get('peak_vram_mib')}"
    )
    if report.get("status") == "pass":
        print("[OK] Official MMDetection Mask2Former fixture passed")
    else:
        print("[FAIL] Official MMDetection Mask2Former fixture failed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
