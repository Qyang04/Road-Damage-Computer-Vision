"""Build the evidence-bound final three-crack Stage-B dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pothole_mix_final_dataset import (  # noqa: E402
    build_pothole_mix_three_class_dataset,
)


def main(argv: list[str] | None = None) -> int:
    """Run immutable dataset construction."""

    args = _parse_args(argv)
    try:
        report = build_pothole_mix_three_class_dataset(
            selected_archive_path=args.selected_archive,
            selected_archive_sha256=args.selected_archive_sha256,
            conversion_policy_path=args.conversion_policy,
            conversion_policy_sha256=args.conversion_policy_sha256,
            provenance_report_path=args.provenance_report,
            provenance_report_sha256=args.provenance_report_sha256,
            split_audit_report_path=args.split_audit_report,
            split_audit_report_sha256=args.split_audit_report_sha256,
            scene_policy_path=args.scene_policy,
            scene_policy_sha256=args.scene_policy_sha256,
            project_config_path=args.project_config,
            project_config_sha256=args.project_config_sha256,
            output_dir=args.output_dir,
            seed=args.seed,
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
    summary = report["summary"]
    destination = Path(args.output_dir).resolve()
    print("[OK] Final three-class Stage-B dataset constructed")
    print(
        f"Summary: images: {summary['candidate_images']}; "
        f"classes: {summary['classes']}; "
        f"max instances: {summary['max_instances_per_image']}"
    )
    print("[INFO] Existing data/splits was not changed")
    print("[INFO] Training dataset ready: NO")
    print(f"[OK] Dataset: {destination}")
    print(f"[OK] Report: {destination / 'construction_report.json'}")
    print(f"[OK] Manifest: {destination / 'dataset_manifest.json'}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-archive", required=True)
    parser.add_argument("--selected-archive-sha256", required=True)
    parser.add_argument("--conversion-policy", required=True)
    parser.add_argument("--conversion-policy-sha256", required=True)
    parser.add_argument("--provenance-report", required=True)
    parser.add_argument("--provenance-report-sha256", required=True)
    parser.add_argument("--split-audit-report", required=True)
    parser.add_argument("--split-audit-report-sha256", required=True)
    parser.add_argument("--scene-policy", required=True)
    parser.add_argument("--scene-policy-sha256", required=True)
    parser.add_argument("--project-config", default="config.yaml")
    parser.add_argument("--project-config-sha256", required=True)
    parser.add_argument(
        "--output-dir",
        default="data/stage_b_three_class_v1",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
