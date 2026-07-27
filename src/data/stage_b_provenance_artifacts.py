"""Atomic publication of Stage-B provenance reports."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any


def publish_provenance_report(
    destination: str | Path,
    report: dict[str, Any],
) -> None:
    """Atomically publish JSON and Markdown evidence outside the dataset."""

    output_dir = Path(destination).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.tmp-{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        report_bytes = (
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        (staging / "provenance_report.json").write_bytes(report_bytes)
        (staging / "summary.md").write_text(
            _render_summary(report),
            encoding="utf-8",
        )
        staging.rename(output_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _render_summary(report: dict[str, Any]) -> str:
    summary = report["summary"]
    gate = "PASSED" if summary["r2_exit_gate_passed"] else "NOT PASSED"
    lines = [
        "# Stage-B Provenance Reconstruction",
        "",
        "This report is diagnostic only. No dataset file was rewritten, moved, "
        "quarantined, or deleted.",
        "",
        f"R2 exit gate: **{gate}**",
        "",
        "## Coverage",
        "",
        "| Record | Resolved | Ambiguous | Unresolved | Total |",
        "|---|---:|---:|---:|---:|",
        (
            f"| Images | {summary['images_resolved']} | "
            f"{summary['images_ambiguous']} | {summary['images_unresolved']} | "
            f"{summary['images_total']} |"
        ),
        (
            f"| Annotations | {summary['annotations_resolved']} | "
            f"{summary['annotations_ambiguous']} | "
            f"{summary['annotations_unresolved']} | "
            f"{summary['annotations_total']} |"
        ),
        "",
        "## Evidence Policy",
        "",
        "- Images are matched only by exact SHA-256 file bytes.",
        "- Duplicate exact hashes require unique class/geometry evidence.",
        "- Perceptual hashes and image-ID ranges are not used.",
        "- Unresolved or ambiguous records are not silently accepted.",
        "",
        "## Source Catalogues",
        "",
    ]
    if report["source_catalogues"]:
        lines.extend(
            (
                "| Dataset | Version | Images indexed | Annotations | "
                "Licence/citation |",
                "|---|---|---:|---:|---|",
            )
        )
        for item in report["source_catalogues"]:
            reference = item["licence_or_citation_reference"] or "missing"
            lines.append(
                f"| {item['dataset']} | {item['version']} | "
                f"{item['indexed_images']} | {item['annotations']} | "
                f"{reference} |"
            )
    else:
        lines.append("No expected source catalogue was available.")
    lines.extend(
        (
            "",
            "## Evidence Files",
            "",
            "- [provenance_report.json](provenance_report.json)",
            "",
        )
    )
    return "\n".join(lines)
