"""Check the pinned OpenMMLab and CUDA environment for MiT-Mask2Former."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mit_mask2former.environment import check_environment  # noqa: E402


def main(
    argv: list[str] | None = None,
    *,
    checker: Callable[[], dict[str, object]] = check_environment,
) -> int:
    """Run the gate and return zero only when every required check passes."""

    args = _parse_args(argv)
    report = checker()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0 if report.get("status") == "pass" else 2


def _print_human_report(report: dict[str, object]) -> None:
    versions = report.get("versions", {})
    system = report.get("system", {})
    print(f"Versions: {json.dumps(versions, sort_keys=True)}")
    print(f"System: {json.dumps(system, sort_keys=True)}")
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        checks = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        status = str(check.get("status", "fail")).upper()
        print(f"[{status}] {check.get('name')}: {check.get('detail')}")
    if report.get("status") == "pass":
        print("[OK] MiT-Mask2Former environment gate passed")
    else:
        print("[FAIL] MiT-Mask2Former environment gate failed")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the complete report as JSON",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
